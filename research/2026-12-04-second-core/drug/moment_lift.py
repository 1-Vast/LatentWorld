"""Modify a mixing measure along feasible simplex chords without changing its first two moments."""
from pathlib import Path
import json,sys,time
import numpy as np
from triples import base,external,CloneFateReference,maxent
from src.world.lineage import CloneFateState


def moments(c,w):
    k=c.shape[1]
    return (c.T@((w[:,None,None]*c[:,:,None]*c[:,None,:]).reshape(len(w),-1))).reshape(k,k,k)


def entropy(t):
    return -(t*np.log(t.clip(1e-300))).sum()


def lift(state,blind=False):
    c,w=state.components,state.weights
    ids=np.argsort(-w,kind="stable")[:128]
    ids=np.random.default_rng(3901).permutation(ids)
    ids=ids[:2*(len(ids)//2)].reshape(-1,2)
    if not len(ids):return state,0.
    i,j=ids.T
    v=c[j];d=c[i]-v;mass=w[i]+w[j];mu=w[i]/mass;var=mu*(1-mu)
    # Bound extrapolation on each simplex chord; coordinates remain probabilities.
    lower=np.where(d>1e-15,-v/np.where(d>1e-15,d,1),-np.inf).max(1).clip(-1,0)
    upper=np.where(d< -1e-15,-v/np.where(d< -1e-15,d,-1),np.inf).min(1).clip(1,2)
    T=moments(c,w);grad=-np.log(T.clip(1e-300))
    dd=d[:,:,None]*d[:,None,:]
    delta3=np.sum((d@grad.reshape(len(grad),-1))*dd.reshape(len(d),-1),axis=1)
    choose=delta3>0 if not blind else np.random.default_rng(218).random(len(i))>.5
    aa=np.where(choose,var/(upper-mu),mu-lower)
    bb=var/aa
    left=v+(mu-aa)[:,None]*d;right=v+(mu+bb)[:,None]*d
    assert min(left.min(),right.min())>=-2e-12
    remain=np.ones(len(c),bool);remain[ids]=False
    nc=np.vstack((c[remain],left.clip(0),right.clip(0)))
    nw=np.r_[w[remain],mass*bb/(aa+bb),mass*aa/(aa+bb)]
    shift=moments(nc,nw)-T
    alpha=1. if blind else max((0.,.25,.5,.75,1.),key=lambda x:entropy(T+x*shift))
    return CloneFateState(np.vstack((c,nc)),np.r_[(1-alpha)*w,alpha*nw]),alpha


def empirical(n):
    k=len(n);eye=np.eye(k); b=n[:,None]*(n[None,:]-eye)
    obs=b[:,:,None]*(n[None,None,:]-eye[:,None,:]-eye[None,:,:])
    return obs/(n.sum()*(n.sum()-1)*(n.sum()-2))


def panel(label):
    if label!="M-csf":
        f=np.load(base/(label+"-forecast.npz"));tr,te=f["train"],f["test"];forecast=f["marginal fixed/own/p"]
    if label in ("CellTag","G-csf","M-csf"):
        a=np.load(external/(label+".npz"))
        y=(a["rep"].sum(1) if label=="CellTag" else np.rint(a["y"]*a["future_n"][:,None]))
        ok=y.sum(1)>=2;y=y[ok]
        if label=="M-csf":
            x=a["x"][ok];role=a["split"][ok];tr=np.flatnonzero(role!="test");te=np.flatnonzero(role=="test")
            # The same training-only baseline marginal is supplied to every joint model.
            xtr=x[tr];idx=np.argsort(-xtr.var(0),kind="stable")[:128];x=x[:,idx]
            sd=np.maximum(x[tr].std(0),.03);from scipy.spatial.distance import cdist
            dist=cdist(x[te]/sd,x[tr]/sd,"sqeuclidean");bw=np.median(cdist(x[tr]/sd,x[tr]/sd,"sqeuclidean"))
            weight=np.exp(-dist/max(bw,.001));weight/=weight.sum(1,keepdims=True)
            p=y[tr]/y[tr].sum(1,keepdims=True);forecast=weight@p+.0001;forecast/=forecast.sum(1,keepdims=True)
    else:y=np.load(base/"umbilical.npz")["y"]
    return y,tr,te,forecast


def test():
    records={};out={};rng=np.random.default_rng(505)
    for label in ("M-csf","DMSO-A","DMSO-B","UM171-A","UM171-B","CellTag","G-csf"):
        y,tr,te,forecast=panel(label);ref=CloneFateReference.fit(y[tr]);v=[];alphas=[];err=0.;elapsed=0.
        for i,idx in enumerate(te):
            n=y[idx]
            if n.sum()<3:continue
            q=forecast[i];st=ref.condition(q/q.sum());orig=moments(st.components,st.weights)
            begin=time.perf_counter();updated,alpha=lift(st);elapsed+=time.perf_counter()-begin
            alphas.append(alpha);random,_=lift(st,True)
            jj=st.pair();mx,_=maxent(st.marginal(),jj)
            emp=empirical(n);fees=[]
            for t in (orig,moments(updated.components,updated.weights),moments(random.components,random.weights),mx):
                err=max(err,max(float(np.abs(t.sum(k)-jj).max()) for k in range(3)))
                cond=np.divide(t,jj[:,:,None],out=np.ones_like(t),where=jj[:,:,None]>0)
                fees.append(float(-(emp*np.log(cond.clip(1e-15))).sum()))
            v.append(fees)
        assert err<2e-7
        ar=np.array(v);di=ar[:,1]-ar[:,0];boot=rng.integers(len(ar),size=(9000,len(ar)))
        out[label]=dict(n=len(ar),NLL=dict(zip(("original","lift","random","same pair max entropy"),ar.mean(0).tolist())),
                        difference=np.quantile(di[boot].mean(1),[.025,.975]).tolist(),max_margin_error=err,
                        average_mixture=float(np.mean(alphas)),seconds_per_clone=elapsed/len(ar))
        records[label+"/loss"]=ar;records[label+"/mix"]=alphas
        Path("moment-results.json").write_text(json.dumps(out,indent=2));np.savez_compressed("moment-loss.npz",**records)
        print(label,out[label],flush=True)


if __name__=="__main__":test()
