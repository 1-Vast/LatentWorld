"""Predict the trained basal state from pretraining RNA and reuse it across roles."""
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from acute_flow import registry

RANK=3
SHRINK=.08
HOLD=(1,1,2)


def archive(acute,static):
    with np.load(acute,allow_pickle=False) as a, np.load(static,allow_pickle=False) as s:
        names,idx=registry(*(a[k] for k in ("unit","history","action","stage")))
        platform=a["platform"][idx]
        assert (platform==platform[:, :1,:1,:1]).all()
        common, ia, ib=np.intersect1d(a["gene"],s["gene"],return_indices=True)
        np.testing.assert_array_equal(a["gene"][ia],s["gene"][ib])
        return names,platform[:,0,0,0],a["expression"][idx][...,ia],s["expression"][:,ib],s["unit"],common


def ridge(x,y,prior=None):
    n,p=x.shape
    scale=max(np.linalg.norm(x)**2/p,1e-12)
    penalty=SHRINK*scale
    v=np.zeros((p,y.shape[-1])) if prior is None else prior
    return np.linalg.solve(x.T@x+penalty*np.eye(p),x.T@y+penalty*v)


def basis_from_static(data,unit):
    _, inv, count=np.unique(unit,return_inverse=True,return_counts=True)
    w=1./(len(count)*count[inv])
    valid=np.isfinite(data)
    x=np.where(valid,data,0)
    mu=(w@x)/np.maximum(w@valid,1e-12)
    factor=np.where(valid,x-mu,0)*np.sqrt(w[:,None])
    vectors=np.linalg.svd(factor,full_matrices=False)[2][:RANK].T
    return vectors


def task_bridge(x,truth,operators,usable):
    xx,yy=[],[]
    for a,t in np.ndindex(2,2):
        if usable[1,a,t+1]:
            xx.append(np.einsum("ni,jo->noij",x,operators[a,t]))
            yy.append(truth[:,a,t])
    for t in range(2):
        if usable[1,:,t+1].all():
            xx.append(np.einsum("ni,jo->noij",x,operators[1,t]-operators[0,t]))
            yy.append(truth[:,1,t]-truth[:,0,t])
    design=np.concatenate(xx).reshape(-1,RANK*RANK)
    target=np.concatenate(yy).reshape(-1,1)
    return ridge(design,target,np.eye(RANK).reshape(-1,1)).reshape(RANK,RANK)


def fit(y,static,source_unit,strict):
    usable=np.ones((2,2,3),dtype=bool)
    if strict:
        usable[HOLD]=False
    genes=np.isfinite(y[:,usable]).all(axis=(0,1)) & (y[:,0,:,0].mean((0,1))>np.log(2))
    y=y[...,genes]
    E=basis_from_static(static[:,genes],source_unit)
    base=y[:,:,:,0].mean(2)
    mean=base.mean(0)
    x=base-mean
    z=x@E
    anchors=np.empty((2,2,2,E.shape[0]))
    for h,a,t in np.ndindex(2,2,2):
        if usable[h,a,t+1]:
            anchors[h,a,t]=y[:,h,a,t+1].mean(0)
    if strict:
        anchors[1,1,1]=anchors[1,0,1]+anchors[0,1,1]-anchors[0,0,1]
    response=np.full((len(y),2,2,2,E.shape[0]),np.nan)
    for h,a,t in np.ndindex(2,2,2):
        if usable[h,a,t+1]:
            response[:,h,a,t]=y[:,h,a,t+1]-anchors[h,a,t]
    v=response@E
    up=np.array([ridge(z.reshape(-1,RANK),v[:,:,a,0].reshape(-1,RANK)) for a in (0,1)])
    mask=usable[:,:,2]
    old,later=v[:,:,:,0][:,mask],v[:,:,:,1][:,mask]
    rho=np.clip(np.sum(old*later,axis=(0,1))/np.maximum(np.sum(old**2,axis=(0,1)),1e-12),.02,1.)
    ops=np.stack([up,up*rho],axis=1)
    marker=np.argsort(-base[:,1].var(0),kind="stable")[:15]
    scoring=np.setdiff1d(np.arange(E.shape[0]),marker)
    H=E[marker]
    gram=H.T@H
    update=np.linalg.solve(gram+max(np.trace(gram)/RANK,1e-12)*np.eye(RANK),H.T).T
    bridges={"state_fitted":ridge(z[:,0],z[:,1],np.eye(RANK)),
             "future_fitted":task_bridge(z[:,0],v[:,1],ops,usable),
             "skip":np.eye(RANK),"fixed_half":.5*np.eye(RANK)}
    return dict(genes=genes,E=E,mean=mean,anchors=anchors,usable=usable,scoring=scoring,
                ops=ops,rho=rho,update=update,marker=marker,bridges=bridges,x=x,response=response)


def direct(x,y,new,kernel=False):
    a=np.asarray(x,dtype=float)
    b=np.asarray(new,dtype=float)
    center=a.mean(0)
    a,b=a-center,b-center
    norm=max(np.mean(np.sum(a**2,axis=1)),1e-12)
    if kernel:
        def K(a,b):
            d=np.sum(a**2,axis=1)[:,None]+np.sum(b**2,axis=1)-2*(a@b.T)
            return np.exp(-np.maximum(d,0)/(2*norm))
    else:
        def K(a,b):
            return a@b.T/norm
    return K(b,a)@np.linalg.solve(K(a,a)+SHRINK*np.eye(len(a)),y-y.mean(0))


def direct_cases(w,new,mode):
    E=w["E"]
    feats=w["x"]
    n=len(new[0])
    base=np.broadcast_to(w["anchors"][1],(n,*w["anchors"][1].shape)).copy()
    open_train=np.stack((feats[:,0],feats[:,0]),axis=1)
    if mode=="open":
        inputs=open_train
    elif mode=="markers":
        inputs=np.concatenate((open_train,feats[:,:,w["marker"]]),axis=-1)
    elif mode=="restart":
        inputs=feats
    else:
        raise ValueError(mode)
    target=w["response"]
    pred={name:base.copy() for name in ("direct_raw","direct_rbf")}
    for a,t in np.ndindex(2,2):
        use=w["usable"][:,a,t+1]
        X=inputs[:,use].reshape(-1,inputs.shape[-1])
        Y=target[:,:,a,t][:,use].reshape(-1,E.shape[0])
        for name,kind in (("direct_raw",False),("direct_rbf",True)):
            pred[name][:,a,t]+=direct(X,Y,new[0],kind)
    return pred


def forward(w,start,observed_markers=None,restart=None,paired=False,controls=True):
    E=w["E"]
    x=start-w["mean"][0]
    z=x@E
    state={name:z@G for name,G in w["bridges"].items()}
    n=len(z)
    state["stage_mean"]=np.zeros_like(z)
    if paired:
        assert n==2
        for name in ("state_fitted","future_fitted"):
            state[name+"_swap"]=z+(state[name]-z)[::-1]
    if observed_markers is not None:
        mark=w["marker"]
        for name in ("state_fitted","future_fitted","skip"):
            z1=state[name]
            issue=observed_markers-w["mean"][1,mark]-z1@E[mark].T
            state[name+"_update"]=z1+issue@w["update"]
    if restart is not None:
        state["observed_restart"]=(restart-w["mean"][1])@E
    projected={name:np.einsum("ni,atij->natj",zz,w["ops"]) for name,zz in state.items()}
    predictions={name:w["anchors"][1]+p@E.T for name,p in projected.items()}
    for name,p in projected.items():
        np.testing.assert_allclose(p[:,:,1],p[:,:,0]*w["rho"],atol=1e-12,rtol=0)
    if controls:
        n=len(start)
        predictions["template_plus_start"]=w["anchors"][1]+x[:,None,None,:]
        args={"open":[x]}
        if observed_markers is not None:
            args["markers"]=[np.c_[x,observed_markers-w["mean"][1,w["marker"]]]]
        if restart is not None:
            args["restart"]=[restart-w["mean"][1]]
        for mode,new in args.items():
            predictions.update({name+"_"+mode:p for name,p in direct_cases(w,new,mode).items()})
        raw_latent=w["x"][:,0]@E
        template=np.broadcast_to(w["anchors"][1],(n,*w["anchors"][1].shape)).copy()
        for a,t in np.ndindex(2,2):
            use=w["usable"][:,a,t+1]
            X=np.repeat(raw_latent[:,None],use.sum(),axis=1).reshape(-1,E.shape[1])
            Y=w["response"][:,:,a,t][:,use].reshape(-1,E.shape[0])
            template[:,a,t]+=direct(X,Y,z)
        predictions["direct_latent_open"]=template
    return predictions,state


def errors(actual,pred,score):
    err=(pred-actual)[...,score]
    diff=err[:,1]-err[:,0]
    inc=err[:,:,1]-err[:,:,0]
    return {k:np.mean(v*v,axis=tuple(range(1,v.ndim))) for k,v in (
        ("endpoint4",err[:,:,1]),("endpoint1",err[:,:,0]),("real_change",inc),
        ("branch4",diff[:,1]),("branch1",diff[:,0]),("branch_change",diff[:,1]-diff[:,0]),
        ("exercise4",err[:,1,1]))}


def read_test(y,genes,marker):
    # Only these basal measurements enter forecast. Post-acute outcomes are read in the scorer.
    initial=y[:,0,:,0][:,:,genes].mean(1)
    measured=y[:,1,:,0][:,:,genes].mean(1)
    return initial,measured[:,marker],measured


def numerical(a):
    if isinstance(a,(np.ndarray,np.generic)):
        return a.tolist()
    raise TypeError(type(a))


def run(panel,source,out):
    names,platform,y,static,unit,common=archive(panel,source)
    out.mkdir(exist_ok=True,parents=True)
    folds=[]
    modes=("donor","platform","donor_and_route","swap")
    for mode in modes:
        held_sets=list(combinations(range(len(y)),2)) if mode=="swap" else [(i,) for i in range(len(y))]
        for held in held_sets:
            test=np.array(held)
            train=np.setdiff1d(np.arange(len(y)),test)
            if mode=="platform":
                train=train[platform[train]!=platform[test[0]]]
            w=fit(y[train],static,unit,mode=="donor_and_route")
            start,markers,restart=read_test(y[test],w["genes"],w["marker"])
            paired=mode=="swap"
            predictions,state=forward(w,start,markers,restart,paired,controls=not paired)
            truth=y[test][:,1,:,1:][...,w["genes"]]
            score={k:errors(truth,p,w["scoring"]) for k,p in predictions.items()}
            key=mode+"_"+"_".join(names[test])
            cached={f"pred_{k}":p for k,p in predictions.items()}
            cached.update({f"state_{k}":v for k,v in state.items()})
            np.savez_compressed(out/(key+".npz"),genes=common[w["genes"]],scoring=w["scoring"],
                                test=names[test],train=names[train],truth=truth,E=w["E"],anchors=w["anchors"][1],
                                rho=w["rho"],ops=w["ops"],basal_means=w["mean"],marker=w["marker"],
                                update_gain=w["update"],z0=(start-w["mean"][0])@w["E"],
                                basal_truth=restart,basal_origin=start,
                                **{"bridge_"+m:g for m,g in w["bridges"].items()},**cached)
            folds.append(dict(key=key,mode=mode,test=names[test],train=names[train],platform=platform[test],
                              full_genes=int(w["genes"].sum()),scores=score))
    summary={}
    for mode in modes:
        block=[r for r in folds if r["mode"]==mode]
        models={}
        for name in block[0]["scores"]:
            m={}
            for k in block[0]["scores"][name]:
                by={str(u):[r["scores"][name][k][i] for r in block for i,v in enumerate(r["test"]) if v==u] for u in names}
                per={u:float(np.mean(v)) for u,v in by.items()}
                m[k]={"rmse":float(np.sqrt(np.mean(list(per.values())))),"per_donor_mse":per}
            models[name]=m
        summary[mode]=models
    (out/"scores.json").write_text(json.dumps(dict(summary=summary,folds=folds),default=numerical,indent=2,
                                                allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    run(*(Path(x) for x in sys.argv[1:]))
