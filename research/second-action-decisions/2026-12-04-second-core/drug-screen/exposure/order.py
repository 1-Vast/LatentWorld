"""Separate the value of extra reference measurements from their dose ordering."""
from collections import defaultdict
from itertools import permutations
from pathlib import Path
import json
import numpy as np
import exposure as e


def rearrange(d,mode):
    c=d["curve"];y=c.copy();pos=np.searchsorted(e.LEVEL,d["dose"]);n=len(y);rows=np.arange(n)
    for i,s in enumerate(pos):
        other=np.delete(np.arange(4),s);z=c[i,other]
        if mode=="mean":y[i,other]=z.mean(0,keepdims=True)
        elif mode=="norm":y[i,other]=z[np.argsort((z*z).sum(1),kind="stable")]
        elif mode is not None:y[i,other]=z[list(mode)]
    assert np.array_equal(c[rows,pos],y[rows,pos])
    return y


def parts(d,b,training,testing):
    # Train and query see precisely the same molecular observations except how
    # the three off-target concentrations are labelled or averaged.
    c=np.concatenate((training,testing));pos=np.tile(np.searchsorted(e.LEVEL,d["dose"]),2)
    rows=np.arange(len(pos));at=c[rows,pos]
    low=c[rows,np.maximum(pos-1,0)]-at;hi=c[rows,np.minimum(pos+1,3)]-at
    return {**b,"full":e.gram(c),"slope":e.gram(np.concatenate((low,hi),1)),"at":e.gram(at)}


def direct(d,b,t,v,conf=None):
    pairs=[]
    for kind in ("linear","rbf"):
        c=e.kernel(b["chem"],t,v,kind);r=e.kernel(b["at"],t,v+len(d["g"]),kind)
        f=e.kernel(b["full"],t,v+len(d["g"]),kind);s=e.kernel(b["slope"],t,v+len(d["g"]),kind)
        x=e.kernel(b["x"],t,v,"linear",True)
        pairs.append(tuple((z+2*h+u+k)/5*(1+.3*q) for z,h,u,k,q in zip(c,r,f,s,x)))
    for lam in e.RIDGE:
        for a in (0.,.5,1.):
            if conf is not None and conf!=(lam,a):continue
            k,q=[(1-a)*p+a*r for p,r in zip(*pairs)]
            yield (lam,a),q@(e.weights(k,lam)@d["y"][t])


def main():
    d=e.load();g=d["g"];b=e.features(d);curve=d["curve"]
    chosen=json.loads(Path("scores.json").read_text())["folds"]
    pred={};res=defaultdict(list);units=[];configs=[]
    for k in ("norm","mean"):
        z=rearrange(d,k);kn=parts(d,b,z,z);frozen=[]
        for n,(tr,te) in enumerate(e.folds(g)):
            val=defaultdict(list)
            for it,iv in e.folds(g[tr]):
                t,v=tr[it],tr[iv]
                for conf,out in direct(d,kn,t,v):
                    loss=e.err(out,d["y"][v]);val[conf].extend(loss[g[v]==s].mean() for s in np.unique(g[v]))
            best=min(val,key=lambda c:np.mean(val[c]));frozen.append(best)
            z=next(direct(d,kn,tr,te,best))[1]
            pred[n,k]=z;res[k].extend(e.err(z,d["y"][te]))
        configs.append([k,frozen])
    allperm=list(permutations(range(3)));base=[];random=[]
    for perm in allperm:
        pp=parts(d,b,curve,rearrange(d,perm));loss=[]
        for n,(tr,te) in enumerate(e.folds(g)):
            z=next(direct(d,pp,tr,te,tuple(chosen[n]["direct full"])))[1]
            loss.extend(e.err(z,d["y"][te]));pred[n,str(perm)]=z
            if perm==(0,1,2):units.extend(g[te])
        if perm==(0,1,2):base=loss
        else:random.append(loss)
    res["dose order"]=base;res["wrong other three off-dose order"]=np.mean(random,0)
    units=np.array(units);a=np.unique(units);rng=np.random.default_rng(118)
    draw=rng.integers(len(a),size=(5000,len(a)))
    bline=np.asarray([np.asarray(base)[units==u].mean() for u in a])
    out={}
    for k,v in res.items():
        cur=np.asarray([np.asarray(v)[units==u].mean() for u in a])
        diff=bline-cur
        out[k]=dict(rmse=float(cur.mean()),correct_minus_control=float(diff.mean()),
            correct_wins=int((diff<0).sum()),conditional_interval=np.quantile(diff[draw].mean(1),[.025,.975]).tolist())
    same=(rearrange(d,"norm")==curve).all((1,2))
    Path("ordering.json").write_text(json.dumps(dict(paths=len(g),drugs=len(a),same_sorted=int(same.sum()),
           offdose_wrong_assignments=5,scores=out,train_configs=configs),indent=2))
    np.savez_compressed("order-pred.npz",**{f"{i}/{k}":v.astype(np.float32) for (i,k),v in pred.items()})


if __name__=="__main__":main()
