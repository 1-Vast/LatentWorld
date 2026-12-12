"""End-to-end gains on one shared uncertain population transition."""
import numpy as np
import torch
from torch import nn

from conditional import features

KINDS = ('full','local','direct','constant','point')


def descriptor(x,y,j,fit):
    base = features(x,y,24.)[:9]  # Discard the clock feature.
    align = np.abs(fit.cross).mean()/np.sqrt(fit.vx.mean()*fit.vh.mean())
    partial = 1.-fit.a.noise.mean()/fit.l.noise.mean()
    return np.r_[base,np.log(j+1)*.5,align,partial]


def core_arrays(fit):
    s,l,a = fit.s,fit.l,fit.a
    scale = 1/np.sqrt(a.length2)
    z = np.stack([s.a,l.a,a.a,a.b,a.noise,fit.vx,fit.vh,fit.cross,scale])
    return z,a.x*scale,l.weight,a.weight-l.weight,a.dist


class Gains(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(12,2)
        nn.init.normal_(self.head.weight,0.,.03)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([1.,0.]))

    def gains(self,f,kind):
        if kind=='constant':
            f = torch.zeros_like(f)
        u,ratio = self.head(f).sigmoid().unbind(-1)
        v = torch.zeros_like(u) if kind in ('local','direct') else u*ratio
        return u,v

    def forward(self,batch,kind):
        q,target,energy,f,direct_f,direct,edge = batch
        if kind=='direct':
            u,_ = self.gains(direct_f,kind)
            preds = torch.lerp(direct[:,:,0],direct[:,:,1],u[:,:,None])
        else:
            u,v = self.gains(f,kind)
            zero = torch.zeros_like(q)
            state = (q,zero,zero,zero,zero)
            outputs = []
            for j in range(f.shape[1]):
                state = step(state,tuple(x[:,j] for x in edge),u[:,j:j+1],v[:,j:j+1],j,
                             kind=='point',j==f.shape[1]-1)
                outputs.append(state[0])
            preds = torch.stack(outputs,1)
        return preds


def step(state,edge,u,v,j,point=False,last=False):
    m,h,p,c,r = state
    z,ref,base,extra,dist = edge
    s,l,a,b,noise,vx,vh,cross,inv = z.unbind(1)
    left = s+u*(l-s)+v*(a-l)
    right = v*b
    weight = u[:,:,None]*base+v[:,:,None]*extra
    diff = ref-(m*inv)[:,None]
    if j==0 or point:
        k = torch.exp(-.5*diff.square().sum(2))
    else:
        scaled = p*inv.square()
        denom = 1+scaled
        k = torch.exp(-.5*(scaled.log1p().sum(1,keepdim=True)+
                           (diff.square()/denom[:,None]).sum(2)))
    delta = (k[:,None]@weight)[:,0]
    mu = left*m+right*h+delta
    mean_h = (m+j*h)/(1+j)
    if point or last:
        return mu,mean_h,p,c,r
    da,db = left-a,right-b
    innovation = noise+da.square()*vx+2*da*db*cross+db.square()*vh
    uncertainty = left.square()*p+2*left*right*c+right.square()*r+innovation
    cov = left*(p+j*c)+right*(c+j*r)
    if j>0:
        grad = (weight*diff*k[:,:,None]).sum(1)*inv/denom
        t = diff*(1+2*scaled).rsqrt()[:,None]
        gram = t@t.transpose(1,2)
        diagonal = gram.diagonal(dim1=1,dim2=2)
        pair = dist+diagonal[:,None,:]+diagonal[:,:,None]+2*gram
        second = torch.exp(-.5*(2*scaled).log1p().sum(1)[:,None,None]-.25*pair)
        var = ((second@weight)*weight).sum(1)-delta.square()
        uncertainty = uncertainty+var.clamp_min(0)+2*grad*(left*p+right*c)
        cov = cov+grad*(p+j*c)
    return mu,mean_h,uncertainty.clamp_min(0),cov/(1+j),(p+2*j*c+j*j*r)/(1+j)**2


def loss(pred,target,energy):
    mse = (pred-target).square().sum(-1)/energy
    groups = [mse[:,0].mean()]
    if mse.shape[1]>=2:
        groups.append(mse[:,1].mean())
    if mse.shape[1]>2:
        groups.append(mse[:,2:].mean())
    return torch.stack(groups).mean(),mse
