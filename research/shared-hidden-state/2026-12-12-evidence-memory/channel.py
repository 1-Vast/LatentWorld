"""Axis-wise reliability of a current measurement and unreconstructed history."""
import torch
from torch import nn

from pooled import step

KINDS = ('full','support','query','local','point','direct')


def features(f,z,state,kind):
    """Global context, axis salience, then conditional state discrepancies."""
    m,h,p,c,r = state
    _,local,a,b,noise,vx,vh,cross,_ = z.unbind(1)
    mask = vx>0
    x = vx.clamp_min(1.e-12)
    y = (noise+a.square()*vx+b.square()*vh+2*a*b*cross).clamp_min(1.e-12)
    gamma = cross/x
    rv = (vh-gamma*cross).clamp_min(1.e-12)
    def relative(z):
        mean = (z*mask).sum(-1,keepdim=True)/mask.sum(-1,keepdim=True)
        return .5*(z/mean).log()
    corr = local*torch.sqrt(x/y)
    conditional = b*torch.sqrt(rv/y)
    valid = vh>1.e-12
    deviation = torch.log1p((h-gamma*m).square()/rv)*valid
    variance = torch.log1p((r-2*gamma*c+gamma.square()*p).clamp_min(0)/rv)*valid
    if kind=='local':
        f = torch.cat([f[:,:10],torch.zeros_like(f[:,10:])],1)
        conditional = deviation = variance = torch.zeros_like(m)
    s = torch.stack((relative(x),relative(y),corr,corr.abs(),conditional,conditional.abs()),-1)
    q = torch.stack((torch.log1p(m.square()/x),torch.log1p(p/x),deviation,variance),-1)
    if kind=='support':
        q = torch.zeros_like(q)
    if kind=='query':
        s = torch.zeros_like(s)
    return f,torch.cat((s,q),-1)*mask[:,:,None]


def fused_step(state,edge,u,v,j,point,last):
    """Fold axis weights before calling J's integral with unit gains."""
    z,ref,base,extra,dist = edge
    s,l,a,b,noise,vx,vh,cross,inv = z.unbind(1)
    left = s+u*(l-s)+v*(a-l)
    right = v*b
    da,db = left-a,right-b
    innovation = noise+da.square()*vx+db.square()*vh+2*da*db*cross
    weight = u[:,None]*base+v[:,None]*extra
    z = torch.stack((left,left,left,right,innovation,vx,vh,cross,inv),1)
    one = torch.ones_like(u[:,:1])
    combined = (z,ref,weight,torch.zeros_like(weight),dist)
    return step(state,combined,one,one,j,point,last)


class Channel(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(22,2)
        nn.init.normal_(self.head.weight,0.,.03)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([1.,0.]))

    def gains(self,f,z,state,kind):
        global_f,axes = features(f,z,state,kind)
        global_logits = nn.functional.linear(global_f,self.head.weight[:,:12],self.head.bias)
        logits = nn.functional.linear(axes,self.head.weight[:,12:])+global_logits[:,None]
        u,ratio = logits.sigmoid().unbind(-1)
        v = torch.zeros_like(u) if kind in ('local','direct') else u*ratio
        return u,v

    def forward(self,batch,kind):
        q,_,_,f,direct_f,direct,edge = batch
        zero = torch.zeros_like(q)
        state = (q,zero,zero,zero,zero)
        preds = []
        for j in range(f.shape[1]):
            if kind=='direct':
                u,_ = self.gains(direct_f[:,j],direct[:,j,2:],state,kind)
                preds.append(torch.lerp(direct[:,j,0],direct[:,j,1],u))
            else:
                pair = tuple(x[:,j] for x in edge)
                u,v = self.gains(f[:,j],pair[0],state,kind)
                state = fused_step(state,pair,u,v,j,kind=='point',j==f.shape[1]-1)
                preds.append(state[0])
        return torch.stack(preds,1)
