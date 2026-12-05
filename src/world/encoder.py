"""RNA canonical state, fixed program anchors, and masked optional conditioning."""
import torch
from torch import nn
from .blocks import Block, CrossBlock, MaskedVector
from .relations import SpatialRelation


class GeneEncoder(nn.Module):
    def __init__(self, c, gene_groups=None, program_matrix=None):
        super().__init__()
        self.c = c
        group = torch.arange(c.genes) * c.groups // c.genes if gene_groups is None else torch.as_tensor(gene_groups, dtype=torch.long)
        if group.shape != (c.genes,) or set(group.tolist()) != set(range(c.groups)):
            raise ValueError('gene groups must cover all groups')
        counts = torch.bincount(group, minlength=c.groups)
        k = int(counts.max())
        index = torch.zeros(c.groups, k, dtype=torch.long)
        exists = torch.zeros(c.groups, k, dtype=torch.bool)
        for i in range(c.groups):
            ids = torch.where(group == i)[0]
            index[i, :len(ids)] = ids
            exists[i, :len(ids)] = True
        self.register_buffer('index', index)
        self.register_buffer('exists', exists)
        self.register_buffer('gene_groups', group)
        if program_matrix is None:
            matrix = torch.nn.functional.one_hot(group, num_classes=c.groups).float()
            self.program_semantics = 'computational_groups_not_curated_pathways'
        else:
            matrix = torch.as_tensor(program_matrix)
            self.program_semantics = 'externally_supplied_fixed_programs'
        if matrix.shape != (c.genes, c.groups):
            raise ValueError('program matrix must match [genes, groups]')
        self.programs = ProgramProjector(matrix)
        self.expr = nn.Linear(3 * k, c.width)
        self.program_features = nn.Linear(3 * c.groups, c.width)
        self.group_embedding = nn.Parameter(torch.randn(c.groups, c.width) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, c.width) * 0.02)
        self.blocks = nn.ModuleList([Block(c.width, c.heads, c.dropout) for _ in range(c.encoder_depth)])
        self.norm = nn.LayerNorm(c.width)
        out = c.latent - c.groups if c.anchor_programs else c.latent
        self.project = nn.Linear(c.width, out)

    @property
    def program_matrix(self):
        return self.programs.matrix

    def forward(self, x, observed, hide=None):
        if x.ndim != 3 or x.shape != observed.shape or x.shape[-1] != self.c.genes or observed.dtype != torch.bool:
            raise ValueError('RNA [B,N,G], bool observed')
        b, n, _ = x.shape
        if hide is None:
            hide = torch.zeros(b, n, self.c.groups, device=x.device, dtype=torch.bool)
        if hide.shape != (b, n, self.c.groups) or hide.dtype != torch.bool:
            raise ValueError('group mask must be bool [B,N,groups]')
        # Program overlap cannot expose genes hidden in a computational group.
        visible_genes = observed & ~hide[..., self.gene_groups]
        if not torch.isfinite(x[visible_genes]).all():
            raise ValueError('nonfinite visible measured RNA')
        anchor, program_mask, coverage = self.programs(x, visible_genes)
        obs = observed[..., self.index] & self.exists
        visible = visible_genes[..., self.index] & self.exists
        vals = x[..., self.index].masked_fill(~visible, 0)
        h = self.expr(torch.cat((vals, obs.to(x.dtype), visible.to(x.dtype)), dim=-1)) + self.group_embedding
        h = h.reshape(b * n, self.c.groups, self.c.width)
        summary = self.program_features(torch.cat((anchor, program_mask.to(x.dtype), coverage), dim=-1))
        cls = self.cls.expand(b * n, -1, -1) + summary.reshape(b * n, 1, self.c.width)
        h = torch.cat((cls, h), dim=1)
        keys = torch.cat((torch.ones(b * n, 1, dtype=torch.bool, device=x.device), obs.any(-1).reshape(b * n, -1)), dim=1)
        for block in self.blocks:
            h = block(h, keys)
        h = self.norm(h).reshape(b, n, self.c.groups + 1, self.c.width)
        residual = self.project(h[:, :, 0])
        z = torch.cat((anchor, residual), dim=-1) if self.c.anchor_programs else residual
        return z, h[:, :, 1:]


class PopulationEncoder(nn.Module):
    """Intrinsic/observed-neighbor streams and optional feature views.

    Global set attention is not a spatial graph. Paired measurements must be
    genuinely paired to source cells under one fixed feature schema. No
    cross-dataset nearest-neighbor pairing is performed or implied.
    """

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.cell = nn.Linear(c.latent, c.width)
        self.relations = SpatialRelation(c)
        self.paired = MaskedVector(c.paired_dim, c.width)
        self.context = MaskedVector(c.context_dim, c.width)
        self.paired_readout = nn.Linear(c.width, c.latent) if c.paired_dim else None
        self.modalities = OptionalModalityFusion(c.width, c.heads, c.dropout, c.modality_dropout)
        self.blocks = nn.ModuleList([Block(c.width, c.heads, c.dropout) for _ in range(c.context_depth)])
        self.slot = nn.Parameter(torch.randn(c.slots, c.width) * 0.02)
        self.pool = CrossBlock(c.width, c.heads, c.dropout)
        self.rna_to_paired = nn.Linear(c.latent, c.group_aux_dim or c.paired_dim) if c.paired_prediction_weight else None

    def forward(self, z, valid, coords=None, paired=None, paired_mask=None, context=None, context_mask=None, coord_valid=None):
        if z.ndim != 3 or z.shape[-1] != self.c.latent or valid.shape != z.shape[:2] or valid.dtype != torch.bool or not valid.any(1).all():
            raise ValueError('nonempty population [B,N,latent] and bool valid')
        b, n, _ = z.shape
        clean_z = z.masked_fill(~valid[..., None], 0)
        if not torch.isfinite(clean_z).all():
            raise ValueError('nonfinite valid population latent')
        h = self.cell(clean_z)
        if coords is not None:
            local, _, _ = self.relations(clean_z, valid, coords, coord_valid)
            h = h + local
        pm = paired_mask & valid[..., None] if paired_mask is not None else None
        pair = self.paired(paired, pm, (b, n, self.c.width), clean_z)
        ctx = self.context(context, context_mask, (b, self.c.width), clean_z)
        pair_present = pm.any(-1) if paired is not None and pm is not None else torch.zeros_like(valid)
        context_present = context_mask.any(-1)[:, None].expand(b, n) & valid if context is not None and context_mask is not None else torch.zeros_like(valid)
        h = h + self.modalities(h, pair, ctx[:, None].expand(b, n, self.c.width), pair_present, context_present)
        for block in self.blocks:
            h = block(h, valid)
        h = h.masked_fill(~valid[..., None], 0)
        slots = self.pool(self.slot[None].expand(b, -1, -1), h, valid)
        return slots, h

    def masked_spatial(self, z, visible, valid, coords, coord_valid=None):
        return self.relations.masked(z, valid, coords, visible, coord_valid)[0]


class ProgramProjector(nn.Module):
    """Map x[..., G] into K fixed coordinates with measurement coverage.

    A[G,K] may contain signed, overlapping program weights. For each program,
    value = sum_g(observed_g * A_gk * x_g) / sum_g(observed_g * abs(A_gk)).
    Coverage is the observed absolute weight divided by the full absolute
    weight. Unobserved values, including NaNs, have exactly zero influence.
    """

    def __init__(self, matrix):
        super().__init__()
        weights = torch.as_tensor(matrix, dtype=torch.float32).detach().clone()
        if weights.ndim != 2 or min(weights.shape) < 1:
            raise ValueError('program matrix must be nonempty [genes, programs]')
        if not torch.isfinite(weights).all() or (weights.abs().sum(0) == 0).any():
            raise ValueError('program matrix must be finite with nonempty programs')
        self.register_buffer('matrix', weights)

    def forward(self, x, observed):
        if x.shape != observed.shape or x.shape[-1] != self.matrix.shape[0] or observed.dtype != torch.bool:
            raise ValueError('program inputs [..., genes] with bool observed mask')
        if not x.is_floating_point():
            raise ValueError('program expression must be floating point')
        if not torch.isfinite(x[observed]).all():
            raise ValueError('nonfinite measured program input')
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        clean = x.masked_fill(~observed, 0).to(dtype)
        weights = self.matrix.to(device=x.device, dtype=dtype)
        available = observed.to(dtype) @ weights.abs()
        full = weights.abs().sum(0)
        mask = available > 0
        values = ((clean @ weights) / available.clamp_min(torch.finfo(dtype).tiny)).masked_fill(~mask, 0)
        coverage = available / full
        return values.to(x.dtype), mask, coverage.to(x.dtype)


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
