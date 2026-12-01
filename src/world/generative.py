"""Decode expression and generate conditional endpoint residual distributions."""
import math
import torch
from torch import nn
from .blocks import CrossBlock


class DecoderResidual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * width, width))

    def forward(self, x):
        return x + self.net(self.norm(x))


class RepresentationDecoder(nn.Module):
    """Predict standardized log-expression, not a raw-count likelihood.

    Optional explicit latent corruption borrows a RAE robustness principle.
    Default forward is deterministic even in train mode when dropout is zero.
    """

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.input = nn.Linear(c.latent, c.width)
        self.blocks = nn.ModuleList([DecoderResidual(c.width, c.dropout) for _ in range(c.decoder_depth)])
        self.output = nn.Sequential(nn.LayerNorm(c.width), nn.Linear(c.width, c.genes))
        self.skip = nn.Linear(c.latent, c.genes, bias=False)

    def forward(self, z, noise_std=0.0):
        if z.shape[-1] != self.c.latent:
            raise ValueError('decoder expects final latent dimension')
        if isinstance(noise_std, bool) or not isinstance(noise_std, (int, float)) or not math.isfinite(noise_std) or noise_std < 0:
            raise ValueError('noise_std must be finite and nonnegative')
        if self.training and noise_std:
            z = z + noise_std * torch.randn_like(z)
        h = self.input(z)
        for block in self.blocks:
            h = block(h)
        return self.output(h) + self.skip(z)


class LatentFlow(nn.Module):
    """Conditional noise-to-endpoint flow; tau is never biological time.

    Queries independently share source/action memory. World-level optional
    centering subsequently couples sample draws; this module does not center.
    Neither mode defines a cell-indexed joint spatial trajectory.
    """

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.input = nn.Linear(c.latent, c.width)
        self.register_buffer('frequencies', torch.tensor([1., 2., 4., 8.]))
        self.time = nn.Sequential(nn.Linear(9, c.width), nn.SiLU(), nn.Linear(c.width, c.width))
        self.blocks = nn.ModuleList([CrossBlock(c.width, c.heads, c.dropout) for _ in range(c.flow_depth)])
        self.output = nn.Sequential(nn.LayerNorm(c.width), nn.Linear(c.width, c.latent))

    def forward(self, r, tau, memory):
        if r.ndim != 3 or r.shape[-1] != self.c.latent or tau.shape != (*r.shape[:2], 1):
            raise ValueError('flow residual [B,N,latent] and tau [B,N,1]')
        if memory.ndim != 3 or memory.shape[0] != r.shape[0] or memory.shape[1] < 1 or memory.shape[2] != self.c.width:
            raise ValueError('flow memory [B,M,width]')
        if not torch.isfinite(r).all() or not torch.isfinite(tau).all() or not torch.isfinite(memory).all():
            raise ValueError('nonfinite flow inputs')
        if (tau < -1e-6).any() or (tau > 1 + 1e-6).any():
            raise ValueError('generative tau must lie in [0,1]')
        phase = math.pi * tau * self.frequencies.to(tau.dtype)
        t = torch.cat((tau, torch.sin(phase), torch.cos(phase)), dim=-1)
        h = self.input(r) + self.time(t)
        for block in self.blocks:
            h = block(h, memory)
        return self.output(h)

    def sample(self, memory, n, steps=12, noise=None):
        if type(n) is not int or type(steps) is not int or n < 1 or steps < 1:
            raise ValueError('positive integer n/steps')
        if memory.ndim != 3 or memory.shape[-1] != self.c.width or memory.shape[1] < 1:
            raise ValueError('flow memory [B,M,width]')
        b = memory.shape[0]
        shape = (b, n, self.c.latent)
        x = torch.randn(shape, device=memory.device, dtype=memory.dtype) if noise is None else noise
        if x.shape != shape or x.device != memory.device or x.dtype != memory.dtype or not torch.isfinite(x).all():
            raise ValueError('noise shape/device/dtype/finite values')
        dt = 1 / steps
        for i in range(steps):
            tau = x.new_full((b, n, 1), i * dt)
            velocity = self(x, tau, memory)
            # Heun integrates a GENERATIVE interpolation, not biological time.
            x = x + 0.5 * dt * (velocity + self(x + dt * velocity, tau + dt, memory))
        return x
