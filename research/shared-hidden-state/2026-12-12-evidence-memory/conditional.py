"""One conditional rule for normalized population vectors of any width."""
import numpy as np
import torch
from torch import nn

from bounded import weights,split,merge
from spectral import SpectralEdge

KINDS = ('curriculum','staged','joint','memoryless','hollow','direct','shared_gate')


def features(x,y,hours):
    """Only paired, observed reference populations can affect these features."""
    if x.shape!=y.shape or x.ndim!=2 or len(x)<2 or not x.shape[1] or hours<=0:
        raise ValueError('aligned population pairs and positive hours required')
    drift = y.mean(0)-x.mean(0)
    a,b = x-x.mean(0),y-y.mean(0)
    xx,yy,xy = [(u*v).mean(0) for u,v in [(a,a),(b,b),(a,b)]]
    vx,vy = max(xx.mean(),1.e-12),max(yy.mean(),1.e-12)
    rho = np.clip(xy.mean()/np.sqrt(vx*vy),-1.,1.)
    local = xy/np.sqrt((xx+.01*vx)*(yy+.01*vy))
    def concentration(u):
        gram = u@u.T
        return np.sqrt((gram*gram).sum())/max(gram.trace(),1.e-12)
    result = np.array([rho,.5*np.log(vy/vx),local.mean(),local.std(),
                       np.arcsinh(np.sqrt((drift**2).mean()/(vx+vy))),
                       concentration(a),concentration(b),np.log(len(x))/4,
                       np.log(x.shape[1])/8,np.log(hours/24)/4])
    if not np.isfinite(result).all():
        raise ValueError('nonfinite edge measurements or schedule')
    return result


class ConditionalTransfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10,16),nn.SiLU(),nn.Linear(16,3))
        self.compensation = nn.Parameter(torch.full((3,),-2.))
        self.shared = nn.Parameter(torch.zeros(()))

    def parameters_at(self,f,kind):
        delta,gate,reg = self.net(f).unbind(-1)
        r = torch.tanh(torch.atanh(f[...,0].clamp(-.995,.995))+.75*torch.tanh(delta))
        alpha = gate.sigmoid()
        if kind=='shared_gate':
            alpha = torch.ones_like(r)*self.shared.sigmoid()
        if kind in ('memoryless','direct'):
            alpha = torch.zeros_like(r)
        return r,alpha,4.*torch.exp(3*torch.tanh(reg))

    @torch.no_grad()
    def edge(self,x,y,hours,sx,sy,kind='curriculum'):
        f = torch.as_tensor(features(x,y,hours),dtype=self.net[0].weight.dtype)
        r,alpha,lam = map(float,self.parameters_at(f,kind))
        edge = SpectralEdge(x/sx,y/sy,lam)
        edge.r,edge.alpha,edge.penalty = r,alpha,lam
        return edge

    def advance(self,v,h,edge,kind):
        f,x,y = edge
        r,alpha,lam = [item[:,None] for item in self.parameters_at(f,kind)]
        left,right = weights(x,lam),weights(y,lam)
        u,z = split(v[:,None],left)
        b = r.sign()*torch.sqrt((alpha*r.abs()*(1-r.abs())).clamp_min(1e-16))
        if kind in ('memoryless','direct'):
            b = torch.zeros_like(b)
        result = merge((r*u[:,0]+b*h)[:,None],z,right)
        return result[:,0],b*u[:,0]+(0. if kind=='hollow' else (1-alpha*r.abs())*h)

    def predict(self,query,adjacent,direct,kind):
        v,h = query[:,0],torch.zeros_like(query[:,0])
        estimates = []
        for e in (direct if kind=='direct' else adjacent):
            if kind=='direct':
                v,h = query[:,0],torch.zeros_like(h)
            v,h = self.advance(v,h,e,kind)
            estimates.append(v)
        return torch.stack(estimates,1)

    def objective(self,errors,kind):
        """Three horizon groups. Errors are normalized squared Euclidean lengths."""
        losses = [errors[:,i].mean()*.5 for i in range(min(2,errors.shape[1]))]
        if errors.shape[1]>2:
            losses.append(.5*errors[:,2:].mean())
        if kind in ('joint','staged') or len(losses)==1:
            return sum(losses)/len(losses)
        logits = self.compensation[:1] if len(losses)==2 else self.compensation[1:]
        total,product = 0.,1.
        for loss,logit in zip(losses,logits.unbind()):
            a = logit.sigmoid()
            penalty = (1-a)*nn.functional.logsigmoid(-logit)+torch.log1p(a)
            total = total+product*(loss+penalty)
            product = product*(1-a)
        return (total+product*losses[-1])/len(losses)
