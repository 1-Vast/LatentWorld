"""Shared static cell encoder with an explicitly masked gene axis."""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, x):
        return x + self.block(x)


class MaskedCellEncoder(nn.Module):
    def __init__(self, genes, width=256, latent=64, depth=4, mode='ae'):
        super().__init__()
        self.mode = mode
        self.register_buffer('mean', torch.zeros(genes))
        self.register_buffer('scale', torch.ones(genes))
        self.project = nn.Linear(genes, width)
        self.mask_project = nn.Linear(genes, width, bias=False)
        nn.init.zeros_(self.mask_project.weight)
        self.blocks = nn.Sequential(*(ResidualBlock(width) for _ in range(depth)), nn.LayerNorm(width))
        self.state = nn.Linear(width, latent)
        self.logvar = nn.Linear(width, latent) if mode == 'vae' else None
        self.decoder = nn.Sequential(nn.Linear(latent, width), nn.GELU(), ResidualBlock(width), nn.Linear(width, genes))
        self.predictor = nn.Sequential(nn.Linear(latent, width), nn.GELU(), nn.Linear(width, latent)) if mode == 'jepa' else None

    def standardized(self, x):
        return (x.float() - self.mean) / self.scale

    def features(self, x, visible=None):
        z = self.standardized(x)
        if visible is None:
            return self.blocks(self.project(z))
        return self.blocks(self.project(z.masked_fill(~visible, 0)) + self.mask_project((~visible).to(z.dtype)))

    def encode(self, x, visible=None):
        return self.state(self.features(x, visible))

    def forward(self, x, visible=None):
        h = self.features(x, visible)
        state = self.state(h)
        divergence = state.new_zeros((), dtype=torch.float32)
        code = state
        if self.logvar is not None:
            mu = state.float()
            logvar = self.logvar(h).float().clamp(-8, 5)
            divergence = (0.5 * (logvar.exp() + mu.square() - 1 - logvar)).mean()
            if self.training:
                code = (mu + (0.5 * logvar).exp() * torch.randn_like(mu)).to(state.dtype)
        return self.decoder(code).float(), state.float(), divergence
