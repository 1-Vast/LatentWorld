"""Freeze a cellwise observation code. All calibration is on the 1A PBMC training cells."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import ustat_state as op
from sources import sha
from ustat_data import BASE,SMALL


def powers(p):
    q=p.unsqueeze(-1)*p.unsqueeze(-2)
    r=q.unsqueeze(-1)*p[...,None,None,:]
    return op.State(p,q,r,r.unsqueeze(-1)*p[...,None,None,None,:])


def distinct(p,full=True):
    """Newton identities on symmetric tensors. p is [axis-batch, cells, 4]."""
    n=p.shape[1]
    if n<4 or p.dtype!=torch.float64:
        raise ValueError('the count correction needs four cells and double precision')
    s=p.sum(1)
    s2=p.transpose(1,2)@p
    a=s.unsqueeze(2)*s.unsqueeze(1)-s2
    moments=[s/n,a/(n*(n-1))]
    if full:
        t=(p.unsqueeze(-1)*p.unsqueeze(-2)).flatten(2)
        s3=(t.transpose(1,2)@p).reshape(-1,4,4,4)
        s4=(t.transpose(1,2)@t).reshape(-1,4,4,4,4)
        b=op._symmetric(a[...,None]*s[:,None,None,:]-2*s[:, :,None,None]*s2[:,None]+2*s3)
        c=op._symmetric(b[...,None]*s[:,None,None,None,:]-3*a[...,None,None]*s2[:,None,None]
                        +6*s[:,:,None,None,None]*s3[:,None]-6*s4)
        moments.extend((b/(n*(n-1)*(n-2)),c/(n*(n-1)*(n-2)*(n-3))))
    for m in moments:
        if m.min() < -1.e-11 or (m.flatten(1).sum(1)-1).abs().max()>1.e-10:
            raise ValueError('invalid U moment')
    return tuple(m.clamp_min(0) for m in moments)


def probabilities(x,knots):
    x=x.double().clamp(min=knots[:,0],max=knots[:,3])
    i=(x[...,None]>=knots[:,1:3]).sum(-1)
    a=torch.arange(x.shape[-1])
    t=(x-knots[a,i])/(knots[a,i+1]-knots[a,i])
    p=x.new_zeros(*x.shape,4)
    return p.scatter_(-1,i[...,None],(1-t)[...,None]).scatter_(-1,(i+1)[...,None],t[...,None])


@dataclass
class Code:
    name: str
    parent: str
    knots: torch.Tensor
    prior: torch.Tensor
    decoder: torch.Tensor
    bias: torch.Tensor

    def decode(self,p):
        return p.reshape(-1,self.decoder.shape[0])@self.decoder.to(p)+self.bias.to(p)


class Frozen:
    def __init__(self,name):
        self.model=None
        key=sha(SMALL)
        if name!='rna':
            from src.world.data import GeneStats
            from src.world.training import load_world,read
            path=(BASE/'production/artifacts/representation.pt' if name=='release'
                  else Path('scale_fits')/name/'representation.pt')
            checkpoint=read(path)
            self.model=load_world(checkpoint,'cpu').eval().requires_grad_(False)
            self.stats=GeneStats(**checkpoint['stats'])
            key=sha(path)
        with np.load(SMALL) as f:
            x=torch.tensor(f['source_x'][f['split']=='train']).reshape(-1,64).double()
        assert x.shape==(2048,64)
        z=self.cells(x)
        if self.model is None:
            k=[]
            for j in range(64):
                v=z[z[:,j]>0,j]
                a,b=np.quantile(v,[.5,.9]) if len(v)>=16 else (1.,3.)
                if b-a<1e-5:
                    a,b=1.,3.
                k.append([0.,a,b,np.log1p(1e4)])
            knots=torch.tensor(k,dtype=torch.float64)
            decoder=(torch.eye(64,dtype=torch.float64)[:,None]*knots[:,:,None]).reshape(256,64)
            bias=x.new_zeros(64)
        else:
            knots=torch.quantile(z,z.new_tensor([.02,.35,.65,.98]),dim=0).T.contiguous()
            assert knots.shape==(16,4)
        assert (knots.diff(dim=1)>1e-8).all()
        q=probabilities(z,knots)
        if self.model is not None:
            h=q.flatten(1)
            u=h-h.mean(0)
            decoder=torch.linalg.solve(u.T@u+torch.eye(u.shape[1]),u.T@(x-x.mean(0)))
            bias=x.mean(0)-h.mean(0)@decoder
        prior=.98*q.mean(0)+.005
        self.code=Code(name,key,knots,prior,decoder,bias)
        if self.model is None:
            torch.testing.assert_close(self.code.decode(q),x,rtol=0,atol=2e-12)
        else:
            # A population-dependent embedding is not an iid cell feature.
            torch.testing.assert_close(self.cells(x[:19].flip(0)),z[:19].flip(0),rtol=1.e-4,atol=2.e-5)

    @torch.no_grad()
    def cells(self,x):
        if self.model is None:
            if x.min()<0 or x.max()>np.log1p(1e4)+1e-6:
                raise ValueError('log1p CP10k observed values required')
            return x.double()
        pieces=[]
        for v in x.float().split(512):
            observed=torch.ones_like(v[None],dtype=torch.bool)
            src=dict(x=self.stats.transform(v[None],observed),observed=observed,
                     valid=torch.ones(1,len(v),dtype=torch.bool))
            pieces.append(self.model.initial_state(src)['z'][0])
        return torch.cat(pieces).double()

    def moments(self,bags,full=True):
        # Group equal lengths for the independent contraction. Never pool across bags.
        n=np.array([len(b) for b in bags])
        order=np.argsort(n,kind='stable')
        d=len(self.code.knots)
        results=[]
        for size in np.unique(n):
            selected=order[n[order]==size]
            limit=max(1,8192//int(size))
            for start in range(0,len(selected),limit):
                ids=selected[start:start+limit]
                raw=torch.tensor(np.stack([bags[i] for i in ids])).reshape(-1,64)
                x=self.cells(raw)
                p=probabilities(x,self.code.knots).reshape(len(ids),size,d,4)
                results.append(distinct(p.transpose(1,2).reshape(-1,size,4),full))
        undo=np.argsort(order)
        result=tuple(torch.cat(parts).reshape(len(n),d,*parts[0].shape[1:])[undo] for parts in zip(*results))
        return op.State(*result) if full else result


def flatten(u):
    return op.State(*(v.flatten(0,1) for v in u))


def check():
    torch.manual_seed(943)
    errors=[]
    for n in (4,5,10,64,192):
        p=torch.randn(12,n,4,dtype=torch.float64).softmax(2)
        for q in (p,torch.nn.functional.one_hot(p.argmax(2),4).double()):
            exact=op.initial(q)
            got=distinct(q)
            errors.append(max(float((a-b).abs().max()) for a,b in zip(exact,got)))
            assert errors[-1]<2e-13
    return max(errors)
