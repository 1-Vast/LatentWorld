"""Constrain future projections to spectral bands of the frozen innovation readout."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from experiment import DATA,Regressor,RANKS,leading,weights,average,measure


def bounded_basis(matrix,s,e,group,kappa):
    _,sigma,vt=np.linalg.svd(matrix,full_matrices=False)
    sigma=sigma[sigma>max(1e-10,sigma[0]*1e-8)]
    values,cols=[],[]
    lo=0
    w=weights(group)
    while lo<len(sigma):
        hi=lo+1
        while hi<len(sigma) and sigma[lo]<=kappa*sigma[hi]:
            hi+=1
        v=vt[lo:hi].T
        a,b=s@v,e@v
        cross=(a*w[:,None]).T@b
        eig,ev=leading(cross+cross.T-(a*w[:,None]).T@a)
        for j in np.flatnonzero(eig>1e-12):
            values.append(eig[j]);cols.append(v@ev[:,j])
        lo=hi
    if not cols:
        return np.empty((matrix.shape[1],0))
    return np.stack(cols,axis=1)[:,np.argsort(values)[::-1]]


def delta(z,y,p,inv,clip):
    dz=y@p
    norm=np.linalg.norm(dz@inv,axis=1)
    origin=np.maximum(np.linalg.norm(z,axis=1),1e-12)
    if clip:
        dz=dz*np.minimum(1,2*origin/np.maximum(norm,1e-12))[:,None]
    return dz


def run(root,study):
    data=dict(np.load(DATA/(study+".npz")))
    ix=data["full"];g=data["culture"];don=data["donor"]
    book={}; diagnostics=[]
    for f in range(5):
        with (root/"strong"/f"{study}-{f}-weights.pkl").open("rb") as item:
            fit,_,mode=pickle.load(item)
        tr,va,te=(data[f"{k}_{f}"] for k in ("train","val","test"))
        j=fit["matrix"];inv=np.linalg.pinv(j,rcond=1e-8)
        def parts(rows):
            x=ix[rows,0].astype(float)
            d,h,y=np.split(fit["head"](x),3,axis=1)
            return (y if mode=="direct_raw" else x+d),h-fit["common"]
        bv,hv=parts(va);bt,ht=parts(te)
        val_signal,test_signal=hv@j,ht@j
        result={"direct":bt}
        aux={};diag={}
        for name,kappa in (("single",1),("band2",2),("band4",4),("free",np.inf),("clip2",np.inf)):
            basis=bounded_basis(j,fit["train_oof_s"],fit["train_oof_e"],fit["train_groups"],kappa)
            cfg=[]
            for r in RANKS:
                v=basis[:,:r];p=v@v.T
                guess=bv+delta(hv,val_signal,p,inv,name=="clip2")
                cfg.append(average(measure(guess,ix[va,2],g[va])))
            rank=RANKS[np.argmin(cfg)]
            v=basis[:,:rank];p=v@v.T
            d=delta(ht,test_signal,p,inv,name=="clip2")
            ratio=np.linalg.norm(d@inv,axis=1)/np.maximum(np.linalg.norm(ht,axis=1),1e-12)
            bound=float(np.linalg.norm(j@p@inv,2))
            if np.isfinite(kappa):
                assert bound<=kappa+1e-6
            if name=="clip2":
                assert np.max(ratio)<=2.+1e-7
            diag[name]=dict(rank=v.shape[1],operator_norm=bound,max_observed_ratio=float(ratio.max()))
            result[name]=bt+d
            swap=[]
            for i,row in enumerate(te):
                peers=(g[te]==g[row])&(don[te]!=don[row])
                swap.append(np.mean((bt[i]+d[peers]-ix[row,2])**2))
            aux[name+"_swap"]=np.array(swap)
        diagnostics.append(diag)
        for n,v in result.items():
            book.setdefault(n,{}).update(measure(v,ix[te,2],g[te]))
        for n,v in aux.items():
            book.setdefault(n,{}).update({str(c):float(np.sqrt(np.mean(v[g[te]==c]))) for c in np.unique(g[te])})
        np.savez_compressed(root/"bounded"/f"{study}-{f}.npz",**result,**aux,test=te,truth=ix[te,2])
    return dict(groups=book,scores={n:average(v) for n,v in book.items()},diagnostics=diagnostics)


if __name__=="__main__":
    folder=Path(sys.argv[1])
    (folder/"bounded").mkdir(exist_ok=True)
    results={n:run(folder,n) for n in ("cuomo","jerber")}
    (folder/"bounded.json").write_text(json.dumps(results,indent=2,allow_nan=False))
