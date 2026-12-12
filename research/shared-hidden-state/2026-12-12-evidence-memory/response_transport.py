"""An operator on paired assay responses. Amounts here are in units of 20 percentage points."""
from typing import NamedTuple

import torch
from torch import nn

KINDS=('transport','rotation','dense','no_protein','no_probe','detached')
BUDGETS=('blind','protein','function','observed')
SCALE=20.


class State(NamedTuple):
    visible: torch.Tensor
    response: torch.Tensor


def network(n,width,out):
    return nn.Sequential(nn.Linear(n,width),nn.Tanh(),nn.Linear(width,out))


class ResponseModel(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.transition=network(3,8,2)
        if kind=='dense':
            self.decoder=network(5,16,1)
        else:
            self.field=network(2,8,2)
            rotation=torch.tensor([[1.,1.],[-1.,1.]],dtype=torch.float64)/2**.5
            self.register_buffer('mix',rotation if kind=='rotation' else torch.eye(2,dtype=torch.float64))

    def inputs(self,s,d):
        if self.kind=='no_protein':
            s=s*torch.tensor([1.,0.],dtype=s.dtype,device=s.device)
        if self.kind=='no_probe':
            d=torch.zeros_like(d)
        return s,d

    def chart(self,s):
        raw=self.field(s.asinh())
        return raw[...,:1],1.2*raw[...,1:].tanh()

    def encode(self,s,d):
        m,l=self.chart(s)
        return State(s,(d-m)*torch.exp(-l))

    def read(self,state):
        m,l=self.chart(state.visible)
        return m+torch.exp(l)*state.response

    def move(self,state,observed=None):
        if observed is None:
            observed=self.propose(state.visible,self.read(state))
        return State(observed,state.response)

    def propose(self,s,d):
        return s+self.transition(torch.cat((s,d),-1).asinh())

    def response(self,s,d,t):
        if self.kind=='dense':
            return self.decoder(torch.cat((s,d,t),-1).asinh())
        # Same matrix product and shared field in the coherent and pair-rotation arms.
        pair=self.mix @ torch.stack((s.asinh(),t.asinh()),-2)
        field=self.field(pair)
        m0,m1=field[...,:1].unbind(-2)
        l0,l1=(1.2*field[...,1:].tanh()).unbind(-2)
        return m1+(d-m0)*(l1-l0).exp()

    def loss(self,s,d,t,y,weights):
        s,d=self.inputs(s,d)
        t,_=self.inputs(t,d)
        proposal=self.propose(s,d)
        open_t=proposal.detach() if self.kind=='detached' else proposal
        open_t,_=self.inputs(open_t,d)
        blind=self.response(s,d,open_t)
        seen=self.response(s,d,t)
        cut=(proposal-t).square().mean(-1,keepdim=True)
        cost=cut+.5*((seen-y).square()+(blind-y).square())
        return (weights*cost).sum()

    def predict(self,s,d,observations):
        s,d=self.inputs(s,d)
        t=self.propose(s,d)
        if observations is not None:
            t=torch.where(torch.isfinite(observations),observations,t)
        t,_=self.inputs(t,d)
        return torch.cat((t,self.response(s,d,t)),-1)
