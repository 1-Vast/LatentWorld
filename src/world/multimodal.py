"""Within-cell optional measurements and sample context, with explicit masks.

The paired input is one caller-defined feature schema. This module does not
recover pairing or align independently measured ATAC/protein cells to RNA.
"""
import torch
from torch import nn


def validate_query_schema(actual, expected):
    """Allow an entirely absent paired view at query time; check every other field exactly."""
    schema = dict(actual)
    if schema.get('paired_names') == [] and 'paired_names' in expected:
        schema['paired_names'] = expected['paired_names']
    if schema != expected:
        raise ValueError('query schema or endpoint protocol differs from checkpoint')


class OptionalModalityFusion(nn.Module):
    """Typed, gated attention to paired/context tokens with zero absent output."""

    def __init__(self, width, heads, dropout=0.0, modality_dropout=0.15):
        super().__init__()
        self.width = width
        self.modality_dropout = modality_dropout
        self.types = nn.Parameter(torch.randn(2, width) * 0.02)
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.gate = nn.Linear(2 * width, width)
        nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, query, paired, context, paired_present, context_present, drop_modalities=True):
        b, n, w = query.shape
        if w != self.width or paired.shape != query.shape or context.shape != query.shape:
            raise ValueError('optional modality tokens must match [B,N,width]')
        if paired_present.shape != (b, n) or context_present.shape != (b, n) or paired_present.dtype != torch.bool or context_present.dtype != torch.bool:
            raise ValueError('optional modality presence must be bool [B,N]')
        present = torch.stack((paired_present, context_present), dim=-1)
        if self.training and self.modality_dropout and drop_modalities:
            # Drop each view coherently for a source sample, not random features.
            keep = torch.rand(b, 1, 2, device=query.device) >= self.modality_dropout
            present = present & keep
        values = torch.stack((paired, context), dim=-2)
        values = (values + self.types).masked_fill(~present[..., None], 0)
        null = query.new_zeros(b, n, 1, w)
        memory = torch.cat((null, values), dim=-2).reshape(b * n, 3, w)
        key_valid = torch.cat((torch.ones(b, n, 1, dtype=torch.bool, device=query.device), present), dim=-1).reshape(b * n, 3)
        q = self.query_norm(query).reshape(b * n, 1, w)
        k = self.memory_norm(memory)
        fused = self.attn(q, k, k, key_padding_mask=~key_valid, need_weights=False)[0].reshape(b, n, w)
        contribution = torch.sigmoid(self.gate(torch.cat((query, fused), dim=-1))) * fused
        return contribution.masked_fill(~present.any(-1, keepdim=True), 0)
