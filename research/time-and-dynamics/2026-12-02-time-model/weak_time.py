"""Frozen supplementary diagnostic: recover phase with no intermediate day labels.

Compare unsupervised rank orientation, two endpoint anchors, training snapshot
order, supervised Beta head, and a nearest reference with all known training days.
Neither the panel state model nor its development choices are retuned.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit

from run import read,paths,scoring
from model import Model

ROOT=Path(__file__).resolve().parent


def evaluate(train,t,x,g,genes,cfg):
    model=Model(train,t,genes)
    T=t[-1]-t[0]
    z=lambda a:model.clock.encode(a)[...,1:]
    row=z(train)
    diffs=np.concatenate([row[:,j]-row[:,i] for i,j in paths(t)])
    def objective(w):
        margin=diffs@w
        return np.logaddexp(0,-margin).mean()+.05*w@w, -(expit(-margin)@diffs)/len(diffs)+.1*w
    opt=minimize(objective,np.zeros(row.shape[-1]),jac=True,method="L-BFGS-B")
    assert opt.success
    def anchored(query,w):
        anchor=np.median(row[:,[0,-1]]@w,axis=0)
        return t[0]+T*np.clip((z(query)@w-anchor[0])/(anchor[1]-anchor[0]),0,1)
    pca=np.eye(row.shape[-1])[0]
    train_centers=row.mean(0)
    def nearest(query):
        return t[cdist(z(query),train_centers).argmin(1)]
    methods={"two_endpoints":lambda q:anchored(q,pca),"order_plus_ends":lambda q:anchored(q,opt.x),
        "beta_all_days":lambda q:model.phase(q,None,{**cfg,"phase":"rna","integrate":False},"rna")[:,0],
        "nearest_all_days":nearest,
        "midpoint":lambda q:np.repeat((t[0]+t[-1])/2,len(q))}
    pairs=paths(t,4)
    def macro(arr):
        return float(np.mean([arr[g==group].mean() for group in np.unique(g)]))
    r={}; archived={}
    plain=z(x)[:,:,0]
    ordinals=[macro(plain[:,i]<plain[:,j])+.5*macro(plain[:,i]==plain[:,j]) for i,j in paths(t)]
    for name,head in methods.items():
        estimated=np.stack([head(x[:,i]) for i in range(len(t))],axis=1)
        out=[]
        for i,j in pairs:
            # Each query knows only its observed origin RNA and prescribed elapsed time.
            phase=estimated[:,i,None]
            val,_=model.advance(x[:,i],phase,t[j]-t[i],cfg)
            out.append(val)
        pred=np.stack(out,axis=1)
        r[name]={"time_mae":macro(abs(estimated-t)),"forecast":scoring(pred,x,g,pairs),
            "pair_order":np.mean([macro(estimated[:,i]<estimated[:,j])+.5*macro(estimated[:,i]==estimated[:,j]) for i,j in pairs])}
        archived[name]=pred;archived[name+"_phase"]=estimated
    archived.update(truth=x[:,[j for i,j in pairs]],group=g,pairs=np.asarray(pairs),t=t)
    return {"methods":r,"unoriented_pc_order":np.mean(ordinals),"flipped_pc_order":1-np.mean(ordinals)},archived


def main():
    cfg=json.loads((ROOT/"development.json").read_text())["incumbent"]
    result={}
    for n in ["cuomo","jerber"]:
        a,b,g,t,genes=read(n,"test")
        result[n],arrays=evaluate(a,t,b,g,genes,cfg)
        np.savez_compressed(ROOT/f"weak_{n}.npz",**arrays)
    with np.load(ROOT/"wot.npz") as f:
        for condition in ["Dox","2i","serum"]:
            def ix(b):
                ids=np.flatnonzero((f["condition"]==condition)&(f["batch"]==b))
                return ids[np.argsort(f["days"][ids])]
            train,held=ix("C1"),ix("C2")
            result[condition],arrays=evaluate(f["x"][None,train],f["days"][train],f["x"][None,held],
                                      np.array(["C2"]),f["gene"],cfg)
            np.savez_compressed(ROOT/f"weak_{condition}.npz",**arrays)
    (ROOT/"weak_time.json").write_text(json.dumps(result,indent=2))
    for k,v in result.items():
        print(k,{n:round(z["forecast"]["macro"],5) for n,z in v["methods"].items()})


if __name__=="__main__":
    main()
