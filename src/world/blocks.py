import torch
from torch import nn

class Block(nn.Module):
    def __init__(self,w,h,drop=0.):
        super().__init__(); self.n1=nn.LayerNorm(w); self.n2=nn.LayerNorm(w)
        self.attn=nn.MultiheadAttention(w,h,dropout=drop,batch_first=True)
        self.ff=nn.Sequential(nn.Linear(w,4*w),nn.GELU(),nn.Dropout(drop),nn.Linear(4*w,w))
    def forward(self,x,valid=None):
        q=self.n1(x); x=x+self.attn(q,q,q,key_padding_mask=None if valid is None else ~valid,need_weights=False)[0]
        return x+self.ff(self.n2(x))

class CrossBlock(nn.Module):
    def __init__(self,w,h,drop=0.):
        super().__init__(); self.nq=nn.LayerNorm(w); self.nm=nn.LayerNorm(w); self.nf=nn.LayerNorm(w)
        self.attn=nn.MultiheadAttention(w,h,dropout=drop,batch_first=True)
        self.ff=nn.Sequential(nn.Linear(w,4*w),nn.GELU(),nn.Dropout(drop),nn.Linear(4*w,w))
    def forward(self,q,m,valid=None):
        k=self.nm(m); q=q+self.attn(self.nq(q),k,k,key_padding_mask=None if valid is None else ~valid,need_weights=False)[0]
        return q+self.ff(self.nf(q))

def masked_mean(x,m):
    return x.masked_fill(~m[...,None],0).sum(1)/m.sum(1,keepdim=True).clamp_min(1)

class MaskedVector(nn.Module):
    """Sample-level covariates or truly paired measurements. Absent view = exact zero."""
    def __init__(self,n,w):
        super().__init__(); self.n=n
        self.net=nn.Sequential(nn.Linear(2*n,w),nn.GELU(),nn.Linear(w,w)) if n else None
    def forward(self,x,m,shape,ref):
        if self.n==0 or x is None:
            if x is not None and x.shape[-1]: raise ValueError('unexpected view')
            return ref.new_zeros(shape)
        if m is None or m.dtype!=torch.bool or x.shape!=m.shape or x.shape[-1]!=self.n or x.shape[:-1]!=shape[:-1]: raise ValueError('view shape/mask')
        if not torch.isfinite(x[m]).all(): raise ValueError('nonfinite measured view')
        return self.net(torch.cat([x.masked_fill(~m,0),m.to(x.dtype)],-1))*m.any(-1,keepdim=True)
