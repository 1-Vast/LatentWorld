"""Fit a clock-constrained common state and matched schedule restrictions."""
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from gram_state import compiled,step,visible

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
T=torch.as_tensor
N=320
METHODS=('gram','drop','origin','blind','direct','wide')


def normalize(d):
    a,x=d['a'],d['x']
    mean=np.zeros(a.max()+1)
    for i in range(1,len(mean)):
        mean[i]=np.log(d['dose'][a==i]).mean()
    return dict(mean=x.mean(0),sd=x.std(0).clip(.05),logdose=mean)


def encode(d,tr,reverse=False):
    x=(d['x']-tr['mean'])/tr['sd']
    a=d['a']
    dose=np.log(np.where(a,d['dose'],1.))-tr['logdose'][a]
    time=d['t'][:,:,None]
    pre=time.clip(max=d['cut'][:,None,None])
    post=time-pre
    z=np.zeros_like(a)
    first,last=(a,z) if reverse else (z,a)
    return dict(x=T(x),a=T(a).long(),dose=T(dose[:,None]),context=T(d['context']),
                first=T(first).long(),last=T(last).long(),t=T(time),t1=T(pre),t2=T(post))


class Gram(nn.Module):
    def __init__(self,nx,A,C,D):
        super().__init__()
        self.v=nn.Sequential(nn.Linear(nx,12),nn.Tanh(),nn.Linear(12,D))
        self.rate=nn.Parameter(torch.tensor(-.5))
        self.lam=nn.Parameter(torch.cat((torch.tensor([-2.5]),.5*torch.randn(A-1))))
        self.direction=nn.Parameter(torch.randn(A,D)*.35)
        self.write=nn.Parameter(torch.randn(A,C+1,D)*.12)
        self.amount=nn.Parameter(torch.randn(A-1,D)*.12)
        self.align=nn.Parameter(torch.zeros(A-1))
        self.A=A

    def parts(self,q):
        # Fix each axis convention by a positive first coordinate.
        k=torch.cat((nn.functional.softplus(self.direction[:,:1]),self.direction[:,1:]),1)
        k=k/(1+(k*k).sum(1,keepdim=True)).sqrt()
        context=torch.cat((torch.ones_like(q['dose']),q['context']),dim=1)
        amount=torch.cat((torch.zeros_like(self.amount[:1]),self.amount),0)
        gamma=.08+4*self.rate.sigmoid()
        def segment(a):
            b=(self.write[a]*context.unsqueeze(-1)).sum(1)+amount[a]*q['dose']
            return (.08+5*self.lam[a].sigmoid())[:,None,None],k[a,None],b[:,None]
        v=self.v(q['x'])[:,None]
        mode=torch.cat((self.align.new_ones(1),self.align.tanh()))
        return v,gamma,segment(q['first']),segment(q['last']),mode[q['a'],None,None]

    def forward(self,q,method='gram',alter=None,report=False):
        if method=='blind':
            q={**q,'x':torch.zeros_like(q['x'])}
        v,gamma,a,b,g=self.parts(q)
        active=(q['a']!=0)[:,None,None]
        middle,m,psi,_=visible(0.,v,q['t1'],gamma,*a)
        if alter is not None:
            # Reassign the cut while preserving the queried timing and readout.
            idx=alter
            m,psi,middle=m[idx],psi[idx],middle[idx]
        if method=='origin':
            m=torch.where(active,v,m)
        if method in ('origin','drop'):
            psi=torch.where(active,psi*0,psi)
        base,_,_,sens=visible(middle,m,q['t2'],gamma,*b)
        coef=sens*psi
        out=base+g*coef
        if report:
            return out,base,coef,g,middle,m,psi
        return out

    def rollout(self,q):
        # Use an explicit common hidden space for the independent branch calculation.
        v,gamma,a,b,_=self.parts(q)
        g=self.align.tanh()
        R=torch.eye(self.A)
        R[1:,0]=g
        R[1:,1:]=torch.diag((1-g*g).sqrt())
        d=v.shape[-1]
        z=torch.zeros(len(v),1,self.A)
        def explicit(a,m):
            p,k,f=a
            u=torch.cat((k,(1-(k*k).sum(-1,keepdim=True)).sqrt()*R[m,None]),-1)
            return gamma,p,u,torch.cat((f,z),-1)
        y,h=step(torch.zeros_like(v),torch.cat((v,z),-1),q['t1'],*explicit(a,q['first']))
        return step(y,h,q['t2'],*explicit(b,q['last']))[0],y,h


def direct_design(q,A):
    # Zero action features before the delayed exposure. Never expose a planned suffix at the cut.
    t,t1,t2=(q[k] for k in ('t','t1','t2'))
    on=(q['a']!=0)[:,None,None]
    exposed=torch.where((q['first']!=0)[:,None,None],t1,t2)*on
    fraction=exposed/t
    age=t-exposed
    amount=q['dose'][:,None]*fraction
    mode=nn.functional.one_hot(q['a'],A).to(t.dtype)[:,None,1:]*fraction
    x=q['x'][:,None].expand(-1,t.shape[1],-1)
    return torch.cat((x,mode,amount,age/4,exposed/4,fraction),-1)


class Direct(nn.Module):
    def __init__(self,width,n,D):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,width),nn.Tanh(),nn.Linear(width,D))

    def forward(self,q):
        return q['t']*self.net(q['design'])


def nparams(model):
    return sum(p.numel() for p in model.parameters())


def build(d,tr,seed,method):
    nx,A,C,D=d['x'].shape[1],len(tr['logdose']),d['context'].shape[1],d['y'].shape[-1]
    torch.manual_seed(seed)
    model=Gram(nx,A,C,D)
    if method in ('direct','wide'):
        n=nx+(A-1)+4
        width=round((nparams(model)-D)/(n+1+D))
        model=Direct(width*(4 if method=='wide' else 1),n,D)
    return model


def train(d,method,seed,path,reverse=False,steps=N):
    norm=normalize(d)
    q=encode(d,norm,reverse)
    q['design']=direct_design(q,len(norm['logdose']))
    y=T(d['y'])
    model=build(d,norm,seed,method)
    opt=torch.optim.AdamW(model.parameters(),lr=.02,weight_decay=.01)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    start=time.process_time()
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        yhat=model(q,method) if isinstance(model,Gram) else model(q)
        loss=(y-yhat).square().mean()
        loss.backward()
        opt.step()
        decay.step()
    elapsed=time.process_time()-start
    assert torch.isfinite(loss)
    if path:
        Path(path).parent.mkdir(exist_ok=True,parents=True)
        torch.save(dict(model=model.state_dict(),standard=norm,seed=seed,kind=method),path)
    return model,norm,dict(steps=steps,seconds=elapsed,parameters=nparams(model),
                           last=float(loss.detach()),seed=seed,method=method,rows=len(y),cells=y.numel())


@torch.no_grad()
def predict(model,norm,method,d,reverse=False,permute=None):
    q=encode(d,norm,reverse)
    if isinstance(model,Gram):
        out,base,coef,g,middle,m,psi=model(q,method,permute,True)
        z=dict(pred=out,base=base,coef=coef,g=g,cut=middle,velocity=m,hidden=psi)
        if method=='gram' and permute is None:
            alt,y,h=model.rollout(q)
            v,gamma,a,b,score=model.parts(q)
            direct=compiled(v,q['t1'],q['t2'],gamma,a,b,score)[0]
            for val,ref in [(alt,out),(y,middle),(direct,out),(h[...,:len(v[0,0])],m)]:
                torch.testing.assert_close(val,ref,atol=1.e-10,rtol=1.e-10)
    else:
        q['design']=direct_design(q,len(norm['logdose']))
        z=dict(pred=model(q))
    return {k:v.numpy() for k,v in z.items()}


def profile(model,norm,d,reverse=False):
    z=predict(model,norm,'gram',d,reverse)
    rows=[]
    for a in range(1,len(norm['logdose'])):
        mask=(d['a']==a)
        b,r=z['coef'][mask],(d['y']-z['base'])[mask]
        den=(b*b).sum()
        val=float((b*r).sum()/den) if den else None
        rows.append(dict(action=a,alignment=float(z['g'][mask][0,0,0]),
                         energy=float(den),sensitivity=float(np.sqrt(np.mean(b*b))),
                         unconstrained=val,clipped=np.clip(val,-1,1) if den else None))
    return rows
