"""Training-side repeat dispersion and reliability-conditioned latent transition fitting."""
from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class Config:
    strength:float=0.
    individual:float=0.
    pool:float=0.
    gate:float=0.
    future:float=.35
    keep:float=.86
    penalty:float=.6
    bend:float=0.
    floor:float=.3
    replicate_input:float=0.


ROUNDS=(("strength",.75),("individual",.55),("pool",.55),("gate",.35),
        ("future",1.),("keep",.96),("penalty",1.6),("bend",.35),
        ("floor",.08),("replicate_input",.4))


def group_weights(groups):
    w=np.array([1./np.sum(groups==g) for g in groups])
    return w/w.sum()


def reliability(x,rep,groups):
    """All summaries use only training histories. Variances refer to the mean of k draws."""
    n,s,d=x.shape
    w=group_weights(groups)
    valid=np.isfinite(rep).all(-1)
    count=valid.sum(2)
    if (count<1).any():raise ValueError("Incomplete training history")
    residual=np.where(valid[:,:,:,None],rep-x[:,:,None,:],0.)
    variance=(residual**2).sum(2)/np.maximum(count-1,1)[:,:,None]
    measured=(count>=2)
    if not measured.any():raise ValueError("No replicated training measurements")
    weighted=w[:,None]*measured
    global_noise=np.einsum("ns,nsd->d",weighted,variance)/weighted.sum()
    pooled=[]
    for day in range(s):
        wday=weighted[:,day]
        pooled.append(wday@variance[:,day]/wday.sum() if wday.sum()>0 else global_noise)
    pooled=np.stack(pooled)
    center=x-np.einsum("n,nsd->sd",w,x)
    changes=center[:,1:]-center[:,:-1]
    between=np.einsum("n,nsd->sd",w,changes**2)/max(1e-8,1-(w*w).sum())
    return dict(variance=variance,pooled=pooled,global_noise=global_noise,measured=measured,
                count=count,between=between,weights=w)


def quality(info,cfg,mode):
    pool=(1-cfg.pool)*info["pooled"]+cfg.pool*info["global_noise"]
    individual=cfg.individual*info["measured"][:,:,None]
    single=(1-individual)*pool[None]+individual*info["variance"]
    noise=single/info["count"][:,:,None]
    noise=noise[:,1:]+noise[:,:-1]
    typical=np.einsum("n,nsd->sd",info["weights"],noise)
    signal=np.maximum(info["between"]-typical,0.)
    rho=signal[None]/np.maximum(signal[None]+noise,1e-12)
    if mode=="precision":
        med=np.median(noise,axis=2,keepdims=True)
        rho=med/np.maximum(med+noise,1e-12)
    if mode=="shuffled":
        # Rotate directions within strata matched for training variation.
        order=np.argsort(info["between"].mean(0))
        shuffled=np.arange(len(order))
        for subset in np.array_split(order,max(1,len(order)//4)):
            shuffled[subset]=np.roll(subset,1)
        rho=rho[:,:,shuffled]
    if mode=="plain":rho=np.ones_like(rho)
    return rho


def fit(parent,base,x,rep,groups,cfg,kind,*,mode="correct"):
    """Common loss for 24 and 48 h heads; the 48 h supervised loss is never removed."""
    t=lambda a:torch.tensor(np.ascontiguousarray(a),dtype=torch.float64)
    w=group_weights(groups)
    z=(x-base.a["reference"])@base.a["basis"]
    r=(rep-base.a["reference"][None,:,None,:])@base.a["basis"]
    info=reliability(z,r,groups)
    rho=quality(info,cfg,mode)
    Z=t(z); W=t(w)
    std=t(parent.scale).clamp(min=1e-5)
    norm=(std*torch.sqrt(std.square().mean())).sqrt()
    rel={1:rho,2:rho[:,:-1]}
    # Independent route selections on identical data. Individual reliabilities modify training only.
    def bounded(a):
        raw=cfg.floor+(1-cfg.floor)*a
        return raw/max(np.einsum("n,nsr->",w,raw)/np.prod(raw.shape[1:]),1e-10)
    loss_w={h:t((1-cfg.strength)+cfg.strength*bounded(val)) for h,val in rel.items()}
    gates={h:t(1-cfg.gate*(1-np.einsum("n,nsr->sr",w,val))) for h,val in rel.items()}
    eye=torch.eye(z.shape[-1],dtype=torch.float64)
    maps={h:t(parent.maps[h]) for h in (1,2)}
    bends={h:t(parent.bend[h]) for h in (1,2)}
    shared={h:torch.nn.Parameter(torch.zeros_like(m[0])) for h,m in maps.items()}
    local={h:torch.nn.Parameter(torch.zeros_like(m)) for h,m in maps.items()}
    curve={h:torch.nn.Parameter(torch.zeros_like(b[0])) for h,b in bends.items()}
    pars=list(shared.values())+list(local.values())
    if cfg.bend:pars+=list(curve.values())
    opt=torch.optim.Adam(pars,lr=.008)
    def effective(h):
        gate=gates[h][:,None,:]
        m=maps[h]+.8*shared[h]+.2*local[h]+(cfg.keep**h-.86**h)*eye
        return cfg.keep**h*eye+(m-cfg.keep**h*eye)*gate,(bends[h]+cfg.bend*curve[h])*gates[h]
    def move(v,h,start=0):
        m,b=effective(h)
        end=start+v.shape[1]
        return torch.einsum("nsr,srv->nsv",v,m[start:end])+(std*torch.tanh(v/std)-v)*b[start:end]
    def error(a,b,weight):
        return torch.sum(W*(((a-b)/norm).square()*weight).mean((1,2)))
    valid=np.isfinite(r).all(-1)
    rr=t(np.nan_to_num(r));rep_w=t(valid/valid.sum(2,keepdims=True))
    for _ in range(40):
        opt.zero_grad()
        first=move(Z[:,:-1],1)
        long=move(Z[:,:-2],2)
        two=move(first[:,:-1],1,1)
        loss=error(first,Z[:,1:],loss_w[1])+error(long,Z[:,2:],.8+.2*loss_w[2])
        loss+=cfg.future*error(two,Z[:,2:],loss_w[2])+ .15*error(two,long,1.)
        if cfg.replicate_input:
            for j in range(rr.shape[2]):
                loss+=cfg.replicate_input*error(move(rr[:,:-1,j],1),Z[:,1:],
                                                rep_w[:,:-1,j,None]*loss_w[1])
        penalty=sum(z.shape[-1]*(shared[h].square().mean()+local[h].square().mean())+
                    cfg.bend*curve[h].square().mean() for h in (1,2))
        (loss+cfg.penalty*penalty).backward()
        opt.step()
    out=[effective(h) for h in (1,2)]
    return kind(base,{i+1:a.detach().numpy() for i,(a,b) in enumerate(out)},
                {i+1:b.detach().numpy() for i,(a,b) in enumerate(out)},parent.scale),info,rho
