"""Observed spatial relations, not causal edges or biological time.
Local patches are intact and limited in size. Missing coordinates mean no graph.
Only visible sender RNA enters masked predictions; hidden cells retain geometry.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def spatial_weights(coords, valid, neighbors, coord_valid=None, visible=None):
    """[B,N,N] row-normalized observed kNN weights, ties included.
    Construct geometry before masking sender expression; do not rewire the graph.
    """
    b,n=valid.shape
    if coords is None:
        if coord_valid is not None and coord_valid.any(): raise ValueError('coordinate mask without coordinates')
        return torch.zeros(b,n,n,device=valid.device)
    cv=valid if coord_valid is None else coord_valid
    if cv.shape!=valid.shape or cv.dtype!=torch.bool or (cv&~valid).any(): raise ValueError('coord_valid')
    if coords.shape[:2]!=valid.shape or coords.shape[-1] not in (2,3) or not torch.isfinite(coords[cv]).all(): raise ValueError('coords')
    if visible is None: visible=valid
    if visible.shape!=valid.shape or visible.dtype!=torch.bool or (visible&~valid).any(): raise ValueError('visible')
    p=coords.masked_fill(~cv[...,None],0).float()
    # Center for numerical stability. No absolute-position feature.
    p=p-(p.sum(1,keepdim=True)/cv.sum(1)[:,None,None].clamp_min(1))
    d=torch.cdist(p,p)
    pair=cv[:,:,None]&cv[:,None,:]&~torch.eye(n,dtype=torch.bool,device=valid.device)[None]
    d=d.masked_fill(~pair,float('inf'))
    cutoff=d.topk(min(neighbors,n),largest=False).values[:,:,-1:]
    edge=pair&(d<=cutoff)&visible[:,None,:]
    w=edge.float()
    return w/w.sum(-1,keepdim=True).clamp_min(1)


class SpatialRelation(nn.Module):
    """Separate neighbor-only relation stream with exact zero when absent."""
    def __init__(self,c):
        super().__init__(); self.neighbors=c.neighbors
        self.sender=nn.Sequential(nn.Linear(c.latent,c.width),nn.GELU(),nn.Linear(c.width,c.width))
        self.context=nn.Sequential(nn.LayerNorm(c.width),nn.Linear(c.width,c.width),nn.GELU(),nn.Linear(c.width,c.width))
        self.to_latent=nn.Linear(c.width,c.latent)
        self.to_modules=nn.Linear(c.width,c.groups)

    def forward(self,z,valid,coords=None,coord_valid=None,visible=None):
        visible=valid if visible is None else visible
        w=spatial_weights(coords,valid,self.neighbors,coord_valid,visible).to(z.dtype)
        # Remove hidden/padded values before sender MLP (including NaN).
        send=self.sender(z.masked_fill(~visible[...,None],0)).masked_fill(~visible[...,None],0)
        has=w.sum(-1)>0
        h=self.context(w@send).masked_fill(~has[...,None],0)
        return h,w,has

    def masked(self,z,valid,coords,visible,coord_valid=None):
        h,w,has=self(z,valid,coords,coord_valid,visible)
        return (self.to_latent(h).masked_fill(~has[...,None],0),
                self.to_modules(h).masked_fill(~has[...,None],0),w,has)


def module_values(x,observed,index,exists):
    """Fixed gene-module means, with explicit measured-module mask.
    Gene membership is supplied upstream; fallback index bins are not pathways.
    """
    mask=observed[...,index]&exists
    value=x[...,index].masked_fill(~mask,0).sum(-1)/mask.sum(-1).clamp_min(1)
    return value,mask.any(-1)


def cross_moment_error(pred,truth,measured,visible,hidden,w):
    """Masked relation target on fixed module coordinates (not a causal matrix).
    Compare cross moments of visible-neighbor contrast and withheld-center contrast.
    Use the visible patch mean as baseline; normalize each module pair separately.
    Both matrices use exactly the same observed-pair support.
    """
    avail=measured&visible[...,None]
    sender=truth.masked_fill(~avail,0)
    patch_count=avail.sum(1,keepdim=True)
    patch_mean=sender.sum(1,keepdim=True)/patch_count.clamp_min(1)
    count=w@avail.to(w.dtype)
    neigh=(w@sender)/count.clamp_min(1e-8)
    aok=(count>0)&(patch_count>0)&hidden[...,None]
    bok=measured&hidden[...,None]&(patch_count>0)
    contrast=(neigh-patch_mean).masked_fill(~aok,0)
    delta=(pred-truth).masked_fill(~bok,0)
    num=contrast.transpose(1,2)@delta
    denom=aok.to(w.dtype).transpose(1,2)@bok.to(w.dtype)
    err=(num/denom.clamp_min(1)).square()
    return (err*(denom>0)).sum()/(denom>0).sum().clamp_min(1)


@dataclass(frozen=True, eq=False)
class ObservedSpatialGraph:
    """An observed dense patch adjacency with explicit physical section identities."""

    adjacency: np.ndarray
    cell_ids: tuple[str, ...]
    section_ids: tuple[str, ...]
    coordinate_unit: str
    provenance: str

    def __post_init__(self):
        cells, sections = tuple(self.cell_ids), tuple(self.section_ids)
        weights = np.array(self.adjacency, dtype=np.float64, copy=True)
        n = len(cells)
        if not n or weights.shape != (n, n) or len(sections) != n:
            raise ValueError('graph, cells and sections must align')
        identifiers = (*cells, *sections, self.coordinate_unit, self.provenance)
        if any(not isinstance(value, str) or not value.strip() for value in identifiers):
            raise ValueError('graph needs cell and section IDs, coordinate units and provenance')
        if len(set(cells)) != n:
            raise ValueError('graph cell IDs must be unique')
        if not np.isfinite(weights).all() or (weights < 0).any() or np.any(weights.diagonal()):
            raise ValueError('graph weights must be finite, nonnegative and free of self loops')
        source, target = np.nonzero(weights)
        section_labels = np.asarray(sections)
        if np.any(section_labels[source] != section_labels[target]):
            raise ValueError('graph edges must stay within the same physical section')
        scale = weights.max(axis=1, keepdims=True)
        np.divide(weights, scale, out=weights, where=scale > 0)
        sums = weights.sum(axis=1, keepdims=True)
        np.divide(weights, sums, out=weights, where=sums > 0)
        weights.setflags(write=False)
        object.__setattr__(self, 'adjacency', weights)
        object.__setattr__(self, 'cell_ids', cells)
        object.__setattr__(self, 'section_ids', sections)


def edge_cross_covariance(values, graph, *, cell_ids, weights=None, symmetrize=True):
    """Calculate the within-section center–neighbor cross-moment over observed edges."""
    values = np.asarray(values, dtype=np.float64)
    n = len(graph.cell_ids)
    if (tuple(cell_ids) != graph.cell_ids or values.ndim != 2 or values.shape[0] != n
            or not values.shape[1] or not np.isfinite(values).all()):
        raise ValueError('finite state rows must match graph cell order')
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    if weights.shape != (n,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('cell weights must be finite, nonnegative and aligned')
    has_edges = graph.adjacency.any(axis=1)
    if not np.any(weights[has_edges] > 0):
        raise ValueError('no positively weighted cells with observed neighbors')
    centered = np.zeros_like(values)
    sections = np.asarray(graph.section_ids)
    for section in set(graph.section_ids):
        local = sections == section
        local_weights = weights[local]
        if local_weights.max() > 0:
            local_weights = local_weights / local_weights.max()
            centered[local] = values[local] - np.average(values[local], axis=0, weights=local_weights)
    edge_weights = weights[has_edges]
    edge_weights = edge_weights / edge_weights.max()
    neighbors = (graph.adjacency @ centered)[has_edges]
    cross = centered[has_edges].T @ (edge_weights[:, None] / edge_weights.sum() * neighbors)
    return (cross + cross.T) / 2 if symmetrize else cross
