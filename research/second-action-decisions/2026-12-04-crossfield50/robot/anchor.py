"""Repeat the measured-state comparison from exactly the same strong history forecast."""
import json
import sys
from pathlib import Path

import numpy as np
from filter import DIRECT, FILTER, Dictionary, Ridge, inputs, score, selector, source_weights


def history(x,y,ids,w,conf,q):
    if conf == ("common",0):
        return np.repeat((w@y[ids])[None,:],len(q),axis=0)
    return Ridge(x[ids],y[ids],w,conf)(q)


def fit_strength(truth,base,update,g):
    w=source_weights(g)
    return float(np.clip((w@((truth-base)*update).sum(1)) /
                         max(w@(update**2).sum(1),1e-12),0.,1.))


def run(study,data,fold,poison=False):
    x,m,y,g,donor,splits=data
    tr,va,te=splits[fold]
    if poison:
        y=y.copy()
        y[te]=12345
    w=source_weights(g[tr])
    pre={c:history(x,y,tr,w,c,x[va]) for c in DIRECT+[("common",0)]}
    conf=selector(pre,y[va],g[va]);baseval=pre[conf]
    base=history(x,y,tr,w,conf,x[te])
    e,r=np.empty_like(m[tr]),np.empty_like(y[tr])
    for group in np.unique(g[tr]):
        take=g[tr]==group
        keep=(~take)&~np.isin(donor[tr],donor[tr][take])
        t=tr[keep];ww=source_weights(g[t])
        r[take]=y[tr[take]]-history(x,y,t,ww,conf,x[tr[take]])
        e[take]=m[tr[take]]-Ridge(x[t],m[t],ww)(x[tr[take]])
    origin=Ridge(x[tr],m[tr],w)
    ev,et=m[va]-origin(x[va]),m[te]-origin(x[te])
    # The validation set determines one scalar for each candidate. All compared
    # update families obey precisely the same correction and selection rule.
    val={"filter":{}, "lowrank":{}, "residual":{}, "observed_direct":{}}
    def add(name,c,v):
        a=fit_strength(y[va],baseval,v,g[va])
        val[name][c]=(baseval+a*v,a)
    ds={k:Dictionary(x[tr],e,r,w,k) for k in (1,3)}
    for c in FILTER:
        rank,bw,power=c
        res=ds[rank].read(x[va],ev,bw,power,True)
        for name in ("filter","lowrank"):
            add(name,c,res[name])
    residuals={c:Ridge(e,r,w,c) for c in DIRECT}
    for c,f in residuals.items():
        add("residual",c,f(ev))
    joint=np.column_stack((x,m))
    direct={}
    # Twelve configurations shared across both feature groups, six for each.
    for j,z in enumerate((m,joint)):
        for kernel in ("linear","rbf"):
            for alpha in (.03,.3,3.):
                c=(j,kernel,alpha)
                direct[c]=Ridge(z[tr],y[tr],w,(kernel,alpha))
                add("observed_direct",c,direct[c](z[va])-baseval)
    out={"anchor":base}; selected={"anchor":conf}
    state={}
    for name,values in val.items():
        c=selector({k:v[0] for k,v in values.items()},y[va],g[va])
        a=values[c][1];selected[name]=(c,a)
        if name in ("filter","lowrank"):
            k,bw,power=c
            res=ds[k].read(x[te],et,bw,power,True)
            d=res[name]
            if name=="filter":
                f=ds[k];out["full_filter"]=base+d
                out["shuffle"]=base+a*res["shuffle"]
                state.update(prior=res["prior"],posterior=res["posterior"],bandwidth=bw,
                             power=power,basis=f.basis,centers=f.centers,width=f.sigma2,
                             rank=k,strength=a,emissions=e,outcomes=r,
                             predict_shift=et,origin=x[te],ref=base)
        elif name=="residual":
            d=residuals[c](et)
        else:
            z=(m,joint)[c[0]]
            d=direct[c](z[te])-base
        out[name]=base+a*d
    c,a=selected["filter"];k,bw,power=c
    iv=[];pv=[]
    for i in range(len(te)):
        js=np.arange(len(te));js=js[js!=i]
        if study!="larry":
            js=js[g[te][js]==g[te][i]]
        if len(js):
            u=ds[k].read(np.repeat(x[te][i:i+1],len(js),axis=0),et[js],bw,power)
            iv.extend([i]*len(js));pv.extend(base[i]+a*u)
    return out,dict(index=np.array(iv,int),values=np.asarray(pv)),state,selected


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    summary={}
    for study in ("larry","cuomo","jerber"):
        data=inputs(study);x,m,y,g,_,splits=data
        preds={}; choices=[];sq=[];ids=[]
        for i,(_,_,te) in enumerate(splits):
            out,sw,s,sel=run(study,data,i)
            choices.append(sel)
            for n,p in out.items():
                preds.setdefault(n,np.zeros_like(y))[te]=p
            for j in np.unique(sw["index"]):
                sq.append(((sw["values"][sw["index"]==j]-y[te[j]])**2).mean())
                ids.append(te[j])
            np.savez_compressed(dest/f"{study}-swap-{i}.npz",**sw)
            np.savez_compressed(dest/f"{study}-belief-{i}.npz",**s,train=splits[i][0],test=te)
        np.savez_compressed(dest/f"{study}-predictions.npz",**preds)
        metrics={n:score(y,p,g) for n,p in preds.items()}
        g0=g[np.array(ids)]; sq=np.array(sq)
        own=score(y[ids],preds["filter"][ids],g0)
        sw=np.array([np.sqrt(sq[g0==j].mean()) for j in np.unique(g0)])
        rng=np.random.default_rng(511)
        diff=metrics["filter"]-metrics["anchor"]
        ci=np.quantile(rng.choice(diff,(20000,len(diff))).mean(1),[.025,.975])
        summary[study]=dict(scores={n:float(v.mean()) for n,v in metrics.items()},choices=choices,
              paired_anchor=dict(more_accurate=int((diff < -1e-9).sum()),interval=ci.tolist()),
              matched_swaps=dict(own=float(own.mean()),swap=float(sw.mean()),
              more_accurate=int((own<sw-1e-9).sum()),groups=len(own)),
              group_rmse={n:v.tolist() for n,v in metrics.items()})
    (dest/"result.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    main(Path(sys.argv[1]))
