"""Shared stochastic tables, differentiable two-step contraction and same-input controls."""
from typing import NamedTuple

import torch
from torch import nn

from ustat_encode import powers,flatten
import ustat_fast as fast
import ustat_state as op


MODES=('shared','direct','suffix','plugin','unary','detach','clock','quartic','flex','reset')


class Query(NamedTuple):
    start: torch.Tensor      # [population, axes, 21, 20]
    schedule: torch.Tensor   # [population, times, metadata]
    degree4: torch.Tensor    # [population, axes, 35]

    def select(self,i):
        return Query(*(x[i] for x in self))


class Prediction(NamedTuple):
    first: fast.Cut
    end: torch.Tensor | None


def query(state,schedule,replacement=False):
    if replacement:
        state=powers(state.u1)
    n,d=state.u1.shape[:2]
    i,j,k,l=op._QUADS
    q4=state.u4[:,:,i,j,k,l]*op._MULT.to(state.u4)
    return Query(fast.pack(flatten(state)).view(n,d,21,20).float(),schedule.float(),q4.float())


def prior(occupancy,degree):
    indices=torch.triu_indices(4,4) if degree==2 else op._QUADS
    retained=torch.eye(4)[indices].mean(0)
    mixture=.75*occupancy[:,None]+.25*retained
    return mixture.log().float()


class Rule(nn.Module):
    """One table generator for all stages. Treatment fields never enter the cell encoder."""
    def __init__(self,occupancy,mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode=mode
        self.d=len(occupancy)
        self.mix=0. if mode=='unary' else .25
        self.stem=nn.Sequential(nn.Linear(2*137,12),nn.Tanh())
        self.head=nn.Linear(12,self.d*40)
        self.register_buffer('base',prior(occupancy,2))
        if mode in ('quartic','flex'):
            self.free=nn.Linear(12,self.d*140)
            self.register_buffer('four',prior(occupancy,4))
            if mode=='flex':
                nn.init.zeros_(self.free.weight)
                nn.init.zeros_(self.free.bias)

    def features(self,current,prefix=None):
        if self.mode=='clock':
            current=current.clone()
            current[:,8:]=0
        if prefix is None:
            prefix=torch.zeros_like(current)
        return self.stem(torch.cat((current,prefix),1))

    def logits(self,current,prefix=None):
        h=self.features(current,prefix)
        return (self.head(h).view(-1,self.d,10,4)+self.base).flatten(0,1)

    def start(self,obs):
        return fast.step1(obs.start.flatten(0,1),self.logits(obs.schedule[:,0]),self.mix)

    def finish(self,obs,cut):
        x,y=obs.schedule.unbind(1)
        direct=self.mode in ('direct','suffix')
        if self.mode in ('quartic','flex'):
            weights=obs.degree4.reshape(-1,1,35)
            free=self.free(self.features(y,x)).view(-1,self.d,35,4)
            if self.mode=='quartic':
                return torch.bmm(weights,(free+self.four).flatten(0,1).softmax(-1))[:,0]
        source=obs.start.flatten(0,1) if direct else cut
        root=fast.step2(source,self.logits(y,x if self.mode=='direct' else None),
                        self.mix,detach=self.mode=='detach')
        if self.mode=='flex':
            offset=torch.bmm(weights,free.flatten(0,1))[:,0]
            root=(root.log()+offset).softmax(-1)
        return root

    def forward(self,obs):
        cut=self.start(obs)
        return Prediction(cut,None if obs.schedule.shape[1]==1 else self.finish(obs,cut))

    def step(self,state,current,*,relative_null=None):
        """Use the full unnormalized state for an unknown number of future intervals."""
        if self.mode in ('direct','suffix','quartic','flex'):
            raise ValueError('direct comparators have no delayed suffix operation')
        inactive=current[:,0]==0
        if relative_null is not None:
            if relative_null.shape!=inactive.shape or relative_null.dtype!=torch.bool:
                raise ValueError('relative_null must be one flag per contemporaneous control')
            inactive=inactive|relative_null
        proposed=op.step(state,self.logits(current),self.mix)
        mask=inactive.repeat_interleave(self.d)
        return op.State(*(torch.where(mask.reshape(-1,*([1]*(x.ndim-1))),x,y)
                          for x,y in zip(state,proposed)))


class World:
    """Inference accepts observed RNA and exogenous transitions separately."""
    def __init__(self,encoder,rule):
        self.encoder=encoder
        self.rule=rule.eval()

    @torch.no_grad()
    def initial_state(self,bags):
        start=flatten(self.encoder.moments(bags))
        if self.rule.mode=='plugin':
            start=powers(start.u1)
        return op.State(*(v.float() for v in start))

    @torch.no_grad()
    def step(self,state,schedule,relative_null=None):
        return self.rule.step(state,schedule,relative_null=relative_null)

    @torch.no_grad()
    def decode(self,state):
        return self.encoder.code.decode(op.read(state))

    @torch.no_grad()
    def rollout(self,state,plans):
        trajectory=[]
        for k in range(plans.shape[1]):
            state=self.step(state,plans[:,k])
            trajectory.append(state)
        return trajectory
