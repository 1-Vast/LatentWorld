"""Positive factorial moments for K=4 population programs. See analysis/core-rebuild.md.

All inputs are batch first. State tensors contain ordered distinct-cell averages
with symmetric axes. Their mass may fall below one after multiple updates.
"""
from collections import Counter
from itertools import combinations_with_replacement, product
from typing import NamedTuple

import torch


class State(NamedTuple):
    u1: torch.Tensor
    u2: torch.Tensor
    u3: torch.Tensor
    u4: torch.Tensor


# Lexicographic unordered pairs and four-tuples, matching torch.triu_indices(4,4).
_PAIRS = torch.tensor([[0,1,2,3],[1,4,5,6],[2,5,7,8],[3,6,8,9]])
_QUADS = torch.tensor(list(combinations_with_replacement(range(4),4))).T
_COUNTS = Counter(tuple(sorted(v)) for v in product(range(4),repeat=4))
_MULT = torch.tensor([_COUNTS[q] for q in combinations_with_replacement(range(4),4)])


def _symmetric(u):
    # Symmetrize the first j axes by inserting slot j in all positions.
    for j in range(2,u.ndim):
        u = sum(u.transpose(i,j) for i in range(1,j+1))/j
    return u


def _probability(p):
    sums = p.sum(-1)
    tol = 2.e-5 if p.dtype==torch.float32 else 1.e-10
    if (p<0).any() or not torch.allclose(sums,torch.ones_like(sums),rtol=0.,atol=tol):
        raise ValueError('finite nonnegative probabilities summing to one are required')


def initial(prob,valid=None):
    """Encode [B,N,4] cell probabilities once with optional [B,N] Boolean mask.

    Positive dynamic programming averages subsets in input order. The final
    symmetrization turns these into averages over ordered draws without replacement.
    """
    if prob.ndim!=3 or prob.shape[-1]!=4 or prob.dtype not in (torch.float32,torch.float64):
        raise ValueError('expected float32 or float64 cell probabilities [B,N,4]')
    if valid is None:
        valid = torch.ones(prob.shape[:2],dtype=torch.bool,device=prob.device)
    if valid.shape!=prob.shape[:2] or valid.dtype!=torch.bool or (valid.sum(1)<4).any():
        raise ValueError('each population needs at least four valid cells')
    _probability(prob[valid].detach())
    x = prob.masked_fill(~valid[...,None],0.)
    counts = valid.cumsum(1).clamp_min(1).to(prob.dtype)
    weights = valid.to(prob.dtype)/counts
    B,N = valid.shape
    moments = [prob.new_ones(B)]+[prob.new_zeros((B,)+(4,)*r) for r in range(1,5)]
    for j in range(N):
        for r in range(min(j+1,4),0,-1):
            w = (r*weights[:,j]).clamp_max(1.).reshape((B,)+(1,)*r)
            take = moments[r-1].unsqueeze(-1)*x[:,j].reshape((B,)+(1,)*(r-1)+(4,))
            moments[r] = (1.-w)*moments[r]+w*take
    return State(*(_symmetric(m) for m in moments[1:]))


def _rules(logits,pair):
    if logits.ndim!=3 or logits.shape[1:]!=(10,4):
        raise ValueError('expected logits [B,10,4] in upper-triangular order')
    if not isinstance(pair,(float,int)) or not 0.<=pair<=1.:
        raise ValueError('pair must be a fixed probability')
    rows = logits.softmax(-1)
    return rows[:,[0,4,7,9]],rows[:,_PAIRS.to(logits.device)]


def _apply(u,rule):
    """Contract the leading one or two input slots and append one output slot."""
    n = rule.ndim-2
    flat = u.reshape(u.shape[0],4**n,-1).transpose(1,2)
    value = torch.bmm(flat,rule.reshape(u.shape[0],4**n,4))
    return value.reshape((u.shape[0],)+u.shape[1+n:]+(4,))


def step(state,logits,pair=.25):
    """One recorded interval. Use [B,10,4] logits and a fixed binary probability.

    Keep the unnormalized subprobability state. Terms demanding more than four
    distinct inputs are absent. Reading normalized moments back into step would
    destroy the mass certificate.
    """
    if state.u1.shape[0]!=logits.shape[0]:
        raise ValueError('state and logits need identical batch sizes')
    A,C = _rules(logits,pair)
    a,b = 1.-pair,pair
    u,v,w,t = state
    first = a*_apply(u,A)+b*_apply(v,C)
    ba = _apply(_apply(w,C),A)
    b4 = _apply(t,C)
    second = a*a*_apply(_apply(v,A),A)+a*b*(ba+ba.transpose(1,2))+b*b*_apply(b4,C)
    baa = _apply(_apply(b4,A),A)
    third = (a**3*_apply(_apply(_apply(w,A),A),A)
             + a*a*b*(baa+baa.transpose(1,2)+baa.transpose(1,3)))
    fourth = a**4*_apply(_apply(_apply(_apply(t,A),A),A),A)
    return State(first,second,third,fourth)


def mass(state):
    """Retained root probability, [B]. One minus this bounds truncation in TV."""
    return state.u1.sum(-1)


def read(state):
    """Conditional root probabilities [B,4]. Keep the original state for continuation."""
    weight = mass(state)
    if not torch.isfinite(weight).all() or (weight<=0).any():
        raise ValueError('no finite positive retained mass for this readout')
    return state.u1/weight[:,None]


def rna(state,anchors,base=None,reference=None):
    """Read [B,G] from a State or [B,4] probabilities with [4,G] or [B,4,G] anchors.

    For paired anchoring supply both a permitted [B,G] base and its [B,4] reference.
    Such a skip must be exposed to every baseline and cannot replace a latent-only test.
    """
    p = read(state) if isinstance(state,State) else state
    if (base is None)!=(reference is None):
        raise ValueError('base and reference must be supplied together')
    if reference is not None:
        p = p-reference
    y = p@anchors if anchors.ndim==2 else torch.bmm(p[:,None],anchors).squeeze(1)
    return y if base is None else base+y


def two_step(start,first,second,pair=.25,direct=False):
    """Equal contraction count. In the direct arm second may encode the entire schedule.

    Supervise both first and second moments at the cut in both arms. The direct
    endpoint cannot read the predicted cut. Its auxiliary cut is still scored.
    """
    middle = step(start,first,pair)
    end = step(start if direct else middle,second,pair)
    return middle,end


def permute(state,order):
    """New program index i reads old index order[i], consistently across all moments."""
    idx = torch.as_tensor(order,device=state.u1.device,dtype=torch.long)
    if idx.shape!=(4,) or not torch.equal(idx.sort().values,torch.arange(4,device=idx.device)):
        raise ValueError('expected a permutation of four program labels')
    result = []
    for moment in state:
        for j in range(1,moment.ndim):
            moment = moment.index_select(j,idx)
        result.append(moment)
    return State(*result)


def bernstein(state,logits,probs=False):
    """Full degree-four direct head on the initial state, with [B,35,4] rows.

    Rows follow combinations_with_replacement(range(4),4). Set probs=True to
    evaluate already normalized coefficients returned by compose().
    """
    if logits.shape!=(len(state.u1),35,4):
        raise ValueError('expected [B,35,4] direct coefficients')
    i,j,k,l = _QUADS.to(state.u4.device)
    weights = state.u4[:,i,j,k,l]*_MULT.to(state.u4)
    _probability(weights.detach())
    if probs:
        _probability(logits.detach())
    values = logits if probs else logits.softmax(-1)
    return torch.bmm(weights[:,None],values).squeeze(1)


def compose(first,second,pair=.25):
    """Translate two typed update tables into degree-four Bernstein probabilities."""
    def effective(logits):
        A,C = _rules(logits,pair)
        return (1.-pair)*.5*(A[:,:,None,:]+A[:,None,:,:])+pair*C
    F,G = effective(first),effective(second)
    i,j,k,l = _QUADS.to(first.device)
    def route(a,b,c,d):
        return torch.einsum('bnr,bns,brst->bnt',F[:,a,b],F[:,c,d],G)
    return (route(i,j,k,l)+route(i,k,j,l)+route(i,l,j,k))/3.

