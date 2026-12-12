"""Small single-stage controls for the fixed branch placement test. Signal units come from the plate."""
import numpy as np
import torch
from torch import nn


SEEDS=(61,419,2053,4099,8209)
TAGS=('main','one_a','one_b','boundary')
# name: implementation, width, initialization offset, post-cut supervision option.
SPECS={
    'T':('T',3,0,'base'), 'O':('O',4,0,'base'), 'S':('S',3,0,'base'),
    'D':('D',4,0,'base'), 'Sum':('Sum',4,0,'base'), 'Dminus':('D',4,0,'omit'),
    'O2':('O',2,0,'base'), 'D2':('D',2,0,'base'), 'D2b':('D',2,10000,'base'),
    'Cal':('Cal',5,0,'base'), 'cutfit':('T',3,0,'clear'),
    'R_keep':('T',3,0,'keep_obs'), 'R_clear':('T',3,0,'clear_obs'),
    'R_direct':('R',3,0,'use_obs')}
REST=('R_keep','R_clear','R_direct')
DIN={'T':12,'S':12,'O':9,'D':9,'Sum':9,'Cal':6,'R':11}


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float64)


def calendar(d,arm):
    """No history feature depends on a future switch. Onset is the first affected block."""
    j=np.arange(21,31)
    start=np.array([999,23,27,29])[arm,None]
    on=(j>=start).astype(float)
    return torch.as_tensor(np.stack((np.ones_like(on),np.broadcast_to(d[:,None],on.shape),
            np.broadcast_to((j-20.)/10,on.shape),on,np.maximum(0,j-start+1)/8.,j==start),-1))


class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.kind,w,k,self.rule=SPECS[name]
        m=DIN[self.kind]
        params=[]
        for seed in SEEDS:
            gen=torch.Generator().manual_seed(seed+k)
            params.append((torch.empty(w,m).uniform_(-m**-.5,m**-.5,generator=gen),
                           torch.empty(w).uniform_(-w**-.5,w**-.5,generator=gen)))
        self.W=nn.Parameter(torch.stack([r[0] for r in params]))
        self.v=nn.Parameter(torch.stack([r[1] for r in params]))

    @property
    def count(self):
        return self.W[0].numel()+self.v[0].numel()

    def activate(self,z):
        h=torch.tanh(torch.bmm(z,self.W.transpose(1,2)))
        return (h*self.v[:,None]).sum(-1),h

    def advance(self,o,h,c,source=None):
        values=[]
        for step in c.unbind(1):
            inputs=[o]
            if self.kind=='T':
                assert source is None
                inputs.append(h)
            elif self.kind=='S':
                inputs.append(source)
            else:
                assert self.kind=='O'
            inputs.append(step.expand(len(SEEDS),-1,-1))
            inc,h=self.activate(torch.cat(inputs,-1))
            y=o[:,:,-1]+inc
            values.append(y)
            o=torch.cat((o[:,:,1:],y.unsqueeze(-1)),-1)
        return torch.stack(values,-1),o,h

    def prefix(self,x,c):
        assert c.shape[1]==2 and not torch.any(c[:,:,3:])
        o=x.expand(len(SEEDS),-1,-1)
        return self.advance(o,torch.zeros_like(o),c,o if self.kind=='S' else None)

    def suffix(self,o,h,c,source=None):
        return self.advance(o,h,c,source)[0]

    def direct(self,x,c,obs=None):
        """One shared map for each prediction horizon. No predicted output enters any input."""
        n,t=c.shape[:2]
        if self.kind=='Cal':
            z=c
        else:
            fixed=torch.cat((x,obs),1) if self.kind=='R' else x
            z=torch.cat((fixed[:,None,:].expand(-1,t,-1),c),-1)
        delta,_=self.activate(z.reshape(1,n*t,-1).expand(len(SEEDS),-1,-1))
        y=delta.reshape(len(SEEDS),n,t)
        if self.kind=='Cal':
            return y
        if self.kind=='Sum':
            y=y.cumsum(-1)
        return fixed[None,:,-1:]+y

    def forward(self,x,c,obs=None):
        if self.kind=='R':
            return torch.cat((obs.expand(len(SEEDS),-1,-1),self.direct(x,c[:,2:],obs)),-1)
        if self.kind in ('D','Sum','Cal'):
            assert obs is None
            return self.direct(x,c)
        y,o,h=self.prefix(x,c[:,:2])
        if obs is not None:
            y=obs.expand(len(SEEDS),-1,-1)
            o=torch.cat((o[:,:,:1],y),-1)
        if self.rule in ('clear','clear_obs'):
            h=torch.zeros_like(h)
        source=x.expand(len(SEEDS),-1,-1) if self.kind=='S' else None
        return torch.cat((y,self.suffix(o,h,c[:,2:],source)),-1)


def balance(day,dose,arm):
    """Equal day, dose, observed programme, then well."""
    z=np.column_stack([day,dose,arm])
    _,idx,size=np.unique(z,axis=0,return_inverse=True,return_counts=True)
    assert len(size)==len(set(day))*9 and set(arm)=={0,1,3}
    return 1./(size[idx]*len(size))


def objective(pred,y,w,omit):
    mask=y.new_tensor([.125]*2+[.25/7]*7+[.5])
    if omit:
        mask[:2]=0.
        mask/=mask.sum()
    # Sum, not average, across disjoint seed parameter blocks.
    return ((pred-y).square()*w[None,:,None]*mask).sum()


def controls(train,x,dose,obs=None):
    """Training-cell mean interpolation, persistence and direct ridge."""
    day,a,levels,y=train['day'],train['arm'],train['dose'],train['values']
    stamp=np.unique(levels)
    avg=np.empty((3,4,10))
    target=y[:,3:]
    for i,dd in enumerate(stamp):
        for j in (0,1,3):
            valid=(levels==dd)&(a==j)
            avg[i,j]=np.mean([(target-y[:,4:5])[valid&(day==s)].mean(0) for s in np.unique(day)],0)
        avg[i,2]=(avg[i,1]+2*avg[i,3])/3
        # All still-identical plans use one fitted prefix, including the cut.
        avg[i,:,:2]=avg[i,[0,1,3],:2].mean(0)
        avg[i,[0,2,3],2:6]=avg[i,[0,3],2:6].mean(0)
        avg[i,[0,3],6:8]=avg[i,[0,3],6:8].mean(0)
        if obs is None:
            w=balance(day,levels,a)
            g=w*(levels==dd)
            avg[i]+=np.average(y[:,4]-y[:,2],weights=g)
    mu=avg[np.searchsorted(stamp,dose)]
    if obs is not None:
        p=obs[:,None,-1:]+mu
        q=np.broadcast_to(obs[:,None,-1:],p.shape).copy()
        p[:,:,:2]=q[:,:,:2]=obs[:,None]
        return dict(R_mean=p,R_last=q)
    p=x[:,None,-1:]+mu
    return dict(mean=p,persist=np.broadcast_to(x[:,None,-1:],p.shape).copy())


def ridge(x,c,y,w,z,plan):
    def features(a,b):
        t=np.broadcast_to(a[:,None],(*b.shape[:2],3))
        return np.concatenate((t,b[:,:,1:],(t[:,:,:,None]*b[:,:,None,1:]).reshape(*b.shape[:2],-1)),2)
    X=features(x,c).reshape(-1,23)
    wt=(w[:,None]*np.array([.125]*2+[.25/7]*7+[.5])).ravel()
    Y=(y-x[:,-1:]).ravel()
    m=wt@X
    s=np.sqrt(wt@((X-m)**2)).clip(.0001)
    X=(X-m)/s
    b=wt@Y
    coef=np.linalg.solve((X.T*wt)@X+.01*np.eye(X.shape[1]),X.T@(wt*(Y-b)))
    return z[:,-1:]+b+((features(z,plan)-m)/s)@coef
