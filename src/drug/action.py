"""Generic exogenous-condition token encoder. No state adapter, compound lookup, or response head.
Feature blocks are externally supplied numerical annotations; intensity is recorded metadata.
"""
from dataclasses import dataclass,asdict
import numpy as np
import torch
from torch import nn
from src.world.blocks import MaskedVector,Block

@dataclass(frozen=True)
class ActionConfig:
    blocks: dict[str,int]
    dim: int=128
    heads: int=4
    depth: int=2
    def __post_init__(self):
        if self.dim<1 or self.heads<1 or self.dim%self.heads or self.depth<1: raise ValueError('action dimensions')
        if not self.blocks or any(not k.isidentifier() or type(v) is not int or v<1 for k,v in self.blocks.items()): raise ValueError('action blocks')
    def to_dict(self): return asdict(self)

class ActionEncoder(nn.Module):
    def __init__(self,c):
        super().__init__(); self.config=c
        self.names=sorted(c.blocks); self.views=nn.ModuleDict({k:MaskedVector(c.blocks[k],c.dim) for k in self.names})
        self.types=nn.Parameter(torch.randn(len(self.names),c.dim)*.02)
        self.recorded=nn.Sequential(nn.Linear(2,c.dim),nn.SiLU(),nn.Linear(c.dim,c.dim))
        self.null=nn.Parameter(torch.zeros(1,1,c.dim))
        self.layers=nn.ModuleList([Block(c.dim,c.heads) for _ in range(c.depth)])
    def forward(self,features,masks,intensity,active):
        if intensity.ndim!=1 or active.shape!=intensity.shape or active.dtype!=torch.bool or not torch.isfinite(intensity).all() or (intensity<0).any(): raise ValueError('recorded intensity and active mask')
        b=len(intensity)
        if set(features)!=set(masks) or not set(features)<=set(self.names): raise ValueError('undeclared feature block')
        tokens=[]; present=[]
        for i,k in enumerate(self.names):
            f=features.get(k); m=masks.get(k)
            if f is not None and (m is None or f.shape!=(b,self.config.blocks[k]) or m.shape!=f.shape or m.dtype!=torch.bool): raise ValueError('action feature shape')
            p=m.any(-1)&active if m is not None else torch.zeros_like(active)
            if f is not None: m=m&active[:,None]
            v=self.views[k](f,m,(b,self.config.dim),intensity)
            tokens.append((v+self.types[i])*p[:,None]); present.append(p)
        observed=torch.stack(present,1)
        if (active&~observed.any(1)).any(): raise ValueError('active condition needs at least one observed descriptor block')
        q=self.null.expand(b,-1,-1)+self.recorded(torch.stack([intensity.masked_fill(~active,0).log1p(),active.to(intensity.dtype)],-1))[:,None]*active[:,None,None]
        h=torch.cat([q,torch.stack(tokens,1)],1); valid=torch.cat([torch.ones_like(active[:,None]),observed],1)
        for layer in self.layers: h=layer(h,valid)
        # Fixed token count; absent tokens are exactly zero. Pooling all valid tokens
        # into one action token ensures world never attends padding or missing blocks.
        return (h.masked_fill(~valid[...,None],0).sum(1)/valid.sum(1,keepdim=True))[:,None]


@dataclass(frozen=True, eq=False)
class ActionFeatures:
    """A recorded feature vector with its ordering, mask and declared provenance."""

    values: np.ndarray
    names: tuple[str, ...]
    known: np.ndarray
    provenance: str
    action_id: str

    def __post_init__(self):
        values = np.array(self.values, dtype=np.float64, copy=True)
        known = np.array(self.known, copy=True)
        names = tuple(self.names)
        if (values.ndim != 1 or not values.size or known.dtype != bool
                or known.shape != values.shape or len(names) != values.size):
            raise ValueError('action values, feature names and boolean mask must align')
        identities = (*names, self.provenance, self.action_id)
        if any(not isinstance(value, str) or not value.strip() for value in identities):
            raise ValueError('action needs nonempty feature names, provenance and identity')
        if len(set(names)) != len(names) or not np.isfinite(values[known]).all():
            raise ValueError('action needs unique feature names and finite known values')
        values.setflags(write=False)
        known.setflags(write=False)
        object.__setattr__(self, 'values', values)
        object.__setattr__(self, 'known', known)
        object.__setattr__(self, 'names', names)

    def contrast(self, reference: 'ActionFeatures'):
        """Subtract a fully observed reference in the same declared feature coordinates."""
        if self.names != reference.names or self.provenance != reference.provenance:
            raise ValueError('action and reference feature coordinates differ')
        if not self.known.all() or not reference.known.all():
            raise ValueError('resolve unknown action features with a training-fitted policy first')
        with np.errstate(over='ignore'):
            delta = self.values - reference.values
        if not np.isfinite(delta).all():
            raise ValueError('action contrast must be finite')
        return delta
