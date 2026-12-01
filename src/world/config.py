"""Capacity presets and explicit representation/conditioning choices.

Default gene groups are computational bins, not curated biological pathways.
"""
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class WorldConfig:
    genes: int
    groups: int = 48
    width: int = 384
    latent: int = 192
    heads: int = 8
    encoder_depth: int = 8
    context_depth: int = 3
    flow_depth: int = 8
    decoder_depth: int = 3
    action_dim: int = 128
    context_dim: int = 0
    paired_dim: int = 0
    neighbors: int = 8
    slots: int = 16
    dropout: float = 0.0
    anchor_programs: bool = True
    modality_dropout: float = 0.15
    latent_noise: float = 0.03
    spatial_effect: bool = False
    center_samples: bool = True

    def __post_init__(self):
        positive = ('genes', 'groups', 'width', 'latent', 'heads', 'encoder_depth',
                    'context_depth', 'flow_depth', 'decoder_depth', 'action_dim',
                    'neighbors', 'slots')
        for key in positive:
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(key)
        if self.groups > self.genes or self.width % self.heads:
            raise ValueError('groups <= genes; width divisible by heads')
        if self.latent <= self.groups:
            raise ValueError('latent must exceed groups to retain residual coordinates')
        for key in ('context_dim', 'paired_dim'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 0:
                raise ValueError('optional dimensions')
        for key in ('dropout', 'modality_dropout'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(key)
        if isinstance(self.latent_noise, bool) or not isinstance(self.latent_noise, (float, int)) or not math.isfinite(self.latent_noise) or self.latent_noise < 0:
            raise ValueError('latent_noise')
        for key in ('anchor_programs', 'spatial_effect', 'center_samples'):
            if type(getattr(self, key)) is not bool:
                raise ValueError(key + ' must be bool')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def small(cls, genes, **kwargs):
        values = dict(genes=genes, groups=min(genes, 8), width=64, latent=24,
                      heads=4, encoder_depth=2, context_depth=1, flow_depth=2,
                      decoder_depth=2, action_dim=32, slots=4)
        values.update(kwargs)
        return cls(**values)

    @classmethod
    def base(cls, genes, **kwargs):
        values = dict(genes=genes, groups=min(genes, 48))
        values.update(kwargs)
        return cls(**values)

    @classmethod
    def large(cls, genes, **kwargs):
        values = dict(genes=genes, groups=min(genes, 64), width=512, latent=256,
                      heads=8, encoder_depth=10, context_depth=4, flow_depth=10,
                      decoder_depth=4, action_dim=256, slots=24)
        values.update(kwargs)
        return cls(**values)
