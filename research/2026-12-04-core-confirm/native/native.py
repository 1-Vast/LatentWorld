"""Real LatentWorld encode → timed state rollout → fate marginals → joint fate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn


HERE=Path(__file__).resolve().parent
LIB=Path("/root/autodl-tmp/lcw_clone_concordance.H7I4lZ9r")
CELL=Path("/root/autodl-tmp/lcw_origin_information50_20261203/panels")
BIDDY=Path("/root/autodl-tmp/lcw_core_transport.bwEjGOBH/biddy")
sys.path[:0]=[str(HERE/"code"),str(LIB)]
from src.world import LatentWorld, WorldConfig
import forecast as fc

STEPS=(12,32,64)
SHRINK=(.05,.25,.55)
CUDA=torch.device("cuda")


def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


class FateWorld(nn.Module):
    def __init__(self,g,k):
        super().__init__()
        self.world=LatentWorld(WorldConfig(genes=g,groups=4,width=24,latent=12,heads=2,
            encoder_depth=1,context_depth=1,flow_depth=1,decoder_depth=1,action_dim=4,slots=2))
        self.readout=nn.Linear(12,k)

    def forward(self,x,start_time,end_time):
        values=x[:,None,:]
        n=len(x)
        source=dict(x=values,observed=torch.ones_like(values,dtype=torch.bool),
                    valid=torch.ones((n,1),device=x.device,dtype=torch.bool),
                    source_time_hours=x.new_full((n,),start_time))
        state=self.world.initial_state(source)
        action=x.new_zeros((n,1,4))
        path=self.world.rollout(state,[action],[action],elapsed_hours=[x.new_full((n,),end_time-start_time)],
                                events=[torch.zeros(n,device=x.device,dtype=torch.long)])
        z=self.world.state_mean(path[-1])
        return self.readout(z),z,self.world.state_mean(state)


def fit(x,y,train,query,timing,steps,dir=None):
    torch.manual_seed(8821)
    model=FateWorld(x.shape[1],y.shape[1]).to(CUDA)
    center=y[train].mean(0)+.0001/y.shape[1]
    center/=center.sum()
    with torch.no_grad():
        model.readout.bias.copy_(torch.tensor(np.log(center),device=CUDA))
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
    x0=x[train].mean(0)
    sd=x[train].std(0).clip(.1)
    xtr=torch.as_tensor((x[train]-x0)/sd,device=CUDA,dtype=torch.float32)
    xt=torch.as_tensor((x[query]-x0)/sd,device=CUDA,dtype=torch.float32)
    ytr=torch.as_tensor(y[train],device=CUDA,dtype=torch.float32)
    results={}
    for i in range(1,max(steps)+1):
        model.train()
        opt.zero_grad()
        logits=model(xtr,*timing)[0]
        loss=-(ytr*logits.log_softmax(-1)).sum(1).mean()
        loss.backward()
        opt.step()
        if i in steps:
            model.eval()
            with torch.no_grad():
                logits,z,z0=model(xt,*timing)
                pred=logits.softmax(-1).double().cpu().numpy()
                results[i]=(pred,center,z.cpu().numpy(),z0.cpu().numpy(),float(loss))
    if dir is not None:
        torch.save({"weights":model.state_dict(),"xmean":torch.tensor(x0),"xstd":torch.tensor(sd),
                    "k":len(center),"g":len(sd),"timing":timing},dir/"native.pt")
    return results


def metadata(panel):
    if panel=="CellTag":
        return CELL,(60.,120.)
    day=int(panel.split("-")[1][1:])
    return BIDDY/f"d{day}-testing",(24.*day,672.)


def freeze(panel,out,poison=False):
    dir=out/panel
    dir.mkdir(parents=True,exist_ok=False)
    fc.ROOT,timing=metadata(panel)
    x,y,split,ids,cls=fc.load(panel)
    tr=np.flatnonzero(split!="test")
    te=np.flatnonzero(split=="test")
    if poison:
        y[te]=np.random.default_rng(784).dirichlet(np.ones(y.shape[1]**2),len(te)).reshape(y[te].shape)
    target=y.sum(2)
    fr=np.array([int(hashlib.sha256(("clone-v1-"+str(g)).encode()).hexdigest()[:12],16)%4 for g in ids])
    folds=[(tr[fr[tr]!=f],tr[fr[tr]==f]) for f in range(4)]
    pred={}; losses={}
    for j,(a,b) in enumerate(folds):
        assert len(b)>0 and len(a)>0
        states=fit(x,target,a,b,timing,STEPS)
        for st,(yp,common,*_) in states.items():
            for sh in SHRINK:
                key=(st,sh)
                val=(1-sh)*yp+sh*common
                pred.setdefault(key,np.zeros_like(target))[b]=val
                losses[key]=losses.get(key,0)+fc.loss(target[b],val).sum()
    st,sh=min(losses,key=losses.get)
    ptr=pred[st,sh][tr]
    raw,center,z,z0,trainloss=fit(x,target,tr,te,timing,[st],dir)[st]
    p=(1-sh)*raw+sh*center
    best1,_,strongp,_,_=fc.fitted(x,target,tr,te,folds)
    best2,_,direct,commonjoint,_=fc.fitted(x,y,tr,te,folds)
    rho=min(np.linspace(0,.98,50),key=lambda r:fc.loss(y[tr],fc.fate_specific(ptr,r)).sum())
    pair={"native independent":p[:,:,None]*p[:,None,:],"native uniform DM":fc.fate_specific(p,rho),
          "native cloud":fc.covariance_model(p,y[tr],.25,.2,False),"RNA direct":direct,
          "common joint":commonjoint, "ridge independent":strongp[:,:,None]*strongp[:,None,:],
          "ridge cloud":fc.covariance_model(strongp,y[tr],.25,.2,False)}
    # 6 paired-IPF shrink settings and a larger train-selected mixture receive
    # the same strictly out-of-fold native origin marginals.
    yt=y[tr]; ftr=fr[tr]
    cov_loss={}; mut_loss={}; emp_grid=(.005,.03,.1,.3,.6,.9)
    for j in range(4):
        a,b=np.flatnonzero(ftr!=j),np.flatnonzero(ftr==j)
        for mix in emp_grid:
            est=fc.covariance_model(ptr[b],yt[a],0,mix,True)
            cov_loss[mix]=cov_loss.get(mix,0)+fc.loss(yt[b],est).sum()
        diag=ptr[b,:,None]*np.eye(len(cls))
        for beta in (0,.1,.25,.5):
            for mix in (.005,.05,.2,.6):
                base=fc.covariance_model(ptr[b],yt[a],beta,mix,False)
                for extra in (0,.1,.25,.5):
                    kk=(beta,mix,extra)
                    mut_loss[kk]=mut_loss.get(kk,0)+fc.loss(yt[b],(1-extra)*base+extra*diag).sum()
    mix=min(cov_loss,key=cov_loss.get)
    pair["native empirical IPF"]=fc.covariance_model(p,yt,0,mix,True)
    beta,m,extra=min(mut_loss,key=mut_loss.get)
    pair["native Dirichlet mixture"]=(1-extra)*fc.covariance_model(p,yt,beta,m,False)+extra*p[:,:,None]*np.eye(len(cls))
    maxerr=max(np.abs(v.sum(2)-p).max() for k,v in pair.items() if k.startswith("native"))
    assert maxerr<5e-5 and np.isfinite(z).all() and np.max(np.abs(z-z0))>0
    np.savez_compressed(dir/"pred.npz",p=p,strongp=strongp,pcommon=np.broadcast_to(center,p.shape),
                        z=z,z0=z0,ids=ids[te],classes=cls,**pair)
    dump(dir/"config.json",dict(n_train=len(tr),n_test=len(te),hours=timing,updates=st,shrink=sh,
        rho=float(rho),mixture=[beta,m,extra],ipf=mix,strong_marginal=best1,strong_direct=best2,
        max_marginal_error=float(maxerr),mean_absolute_latent_displacement=float(np.abs(z-z0).mean()),
        final_train_loss=trainloss,world_module=LatentWorld.__module__))
    digest=hashlib.sha256((dir/"pred.npz").read_bytes()).hexdigest()
    (dir/"pred.sha256").write_text(digest+"\n")


def score(names,out):
    panels={}
    for panel in names:
        key=panel.split("-fold")[0]
        fc.ROOT,timing=metadata(panel)
        x,y,split,ids,cl=fc.load(panel)
        tep=np.flatnonzero(split=="test")
        folder=out/panel
        assert hashlib.sha256((folder/"pred.npz").read_bytes()).hexdigest()==(folder/"pred.sha256").read_text().strip()
        pred=np.load(folder/"pred.npz")
        np.testing.assert_array_equal(pred["ids"],ids[tep])
        m=panels.setdefault(key, {})
        for k in pred.files:
            p=pred[k]
            if p.shape==y[tep].shape:
                m.setdefault(k,[]).extend(fc.loss(y[tep],p).tolist())
            elif k in ("p","strongp","pcommon"):
                m.setdefault(k,[]).extend(fc.loss(y[tep].sum(2),p).tolist())
        m.setdefault("swapped",[]).extend(np.mean([fc.loss(y[tep],np.roll(pred["native cloud"],j,axis=0))
            for j in range(1,len(tep))],axis=0).tolist())
    summary={}
    for label,m in panels.items():
        n=len(m["native cloud"]); w=np.random.default_rng(876).integers(n,size=(10000,n))
        stats={}
        for key,v in m.items():
            diff=np.array(m["p"] if key in ("p","strongp","pcommon") else m["native cloud"])-v
            stats[key]=dict(NLL=float(np.mean(v)),diff=float(diff.mean()),
                            ci=np.quantile(diff[w].mean(1),[.025,.975]).tolist())
        summary[label]=dict(n=n,scores=stats)
    dump(out/"scores.json",summary)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["freeze","score"])
    ap.add_argument("output",type=Path)
    ap.add_argument("--poison",action="store_true")
    ap.add_argument("--panel",action="append")
    opt=ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    names=opt.panel or ["CellTag"]+[f"Biddy-D{d}-fold{k}" for d in [9,12] for k in range(5)]
    if opt.action=="freeze":
        for p in names:
            freeze(p,opt.output,opt.poison)
            print(p,"frozen",flush=True)
    else:
        score(names,opt.output)
