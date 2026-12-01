"""Fixed, signed and possibly overlapping expression-program coordinates.

These are observed expression summaries, not inferred causal activities. The
matrix must be defined without held-out outcomes. One-hot computational bins
are the fallback and must not be described as curated biological pathways.
"""
import torch
from torch import nn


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
