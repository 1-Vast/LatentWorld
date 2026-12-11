"""Rank-matched predictive response spaces with a shared, timed continuation."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from bridge import archive, basis_from_static

RANK=2
ALPHA=.10


def prepare(train,static,units,strict):
    usable=np.ones((2,2,3),bool)
    if strict:
        usable[1,1,2]=False
    keep=np.isfinite(train[:,usable]).all((0,1))&(train[:,0,:,0].mean((0,1))>np.log(2))
    local=train[...,keep]
    mark=np.argsort(-local[:,1,:,0].mean(1).var(0),kind="stable")[:15]
    score=np.setdiff1d(np.arange(keep.sum()),mark)
    cube=np.full((len(train),2,2,len(score)),np.nan)
    valid=usable[:,:,1:].all(axis=1)
    for h,t in np.argwhere(valid):
        cube[:,h,t]=local[:,h,1,t+1][:,score]-local[:,h,0,t+1][:,score]
    x=local[:,0,:,0].mean(1)
    static_basis=basis_from_static(static[:,keep],units)[:,:RANK]
    basis=np.linalg.qr(static_basis[score],mode="reduced")[0]
    return keep,score,x,cube,valid,static_basis,basis


def center(x):
    return x-x.mean(0)


def cross(a,b):
    return a@b.T


def linear_kernel(x,z):
    off=x.mean(0)
    a,b=x-off,z-off
    width=max(float(np.mean(np.sum(a*a,axis=1))),1e-10)
    return cross(a,a)/width,cross(b,a)/width


def fit_predict(x,y,test):
    K,k=linear_kernel(x,test)
    beta=np.linalg.solve(K+ALPHA*np.eye(len(K)),y)
    return k@beta,beta


def pooled(cube,ok):
    both=[]
    for t in range(2):
        observed=cube[:,ok[:,t],t]
        both.append(np.mean(observed-observed.mean(0),axis=1))
    return np.stack(both,axis=1)


def readout_spaces(x,cube,ok,static):
    original=[]
    truth,prior=[],[]
    for h,t in np.argwhere(ok):
        y_h=cube[:,h,t]
        original.append(center(y_h))
        a,b=[],[]
        for donor in range(len(x)):
            train=np.arange(len(x))!=donor
            ca=cube[train][:,ok[:,t],t]
            y=np.mean(ca-ca.mean(0),axis=1)
            p,_=fit_predict(x[train],y,x[donor:donor+1])
            a.append(y_h[donor]-y_h[train].mean(0))
            b.append(p[0])
        truth.extend(a)
        prior.extend(b)
    y=np.vstack(original)
    variance=np.linalg.svd(y,full_matrices=False)[2][:RANK].T
    actual,cv=np.vstack(truth),np.vstack(prior)
    residual=np.vstack([actual,cv])
    _,sig,V=np.linalg.svd(residual,full_matrices=False)
    span=V[sig>1e-11*sig.max()].T
    train_y,train_pred=actual@span,cv@span
    mat=(train_y.T@train_pred+train_pred.T@train_y)/2
    eigen,V=np.linalg.eigh(mat)
    predictive=span@V[:,-RANK:]
    return {"static":static,"variance":variance,"predictable":predictive},eigen[-RANK:]


def recovery(cube,valid,V):
    old,later=[],[]
    for h in np.flatnonzero(valid.all(axis=1)):
        old.append(center(cube[:,h,0])@V)
        later.append(center(cube[:,h,1])@V)
    a,b=np.vstack(old),np.vstack(later)
    diag=np.clip((a*b).sum(0)/np.maximum((a*a).sum(0),1e-12),.02,1.)
    return diag


def direct_rank(x,targets,z):
    K,k=linear_kernel(x,z)
    y=targets.reshape(len(K),-1)
    eig,U=np.linalg.eigh(K)
    eig=np.maximum(eig,0.)
    B=(U*np.sqrt(eig/(eig+ALPHA)))@U.T@y
    W=np.linalg.svd(B,full_matrices=False)[2][:RANK].T
    weight=np.linalg.solve(K+ALPHA*np.eye(len(K)),y)
    full=k@weight
    return full.reshape(len(z),2,-1),(full@W@W.T).reshape(len(z),2,-1),W,weight


def layer(cube,valid,V,x,z,pooled_targets,swaps):
    rho=recovery(cube,valid,V)
    y=pooled_targets@V
    counts=valid.sum(axis=0)
    equiv=(counts[0]*y[:,0]+counts[1]*rho*y[:,1])/(counts[0]+counts[1]*rho**2)
    state,dual=fit_predict(x,equiv,z)
    initial,early=fit_predict(x,y[:,0],z)
    assert np.isfinite(state).all()
    proj=lambda s: np.stack([s@V.T,(s*rho)@V.T],axis=1)
    np.testing.assert_allclose((state*rho**(1/3))*rho**(2/3),state*rho,atol=1e-13,rtol=0)
    result={"joint":proj(state),"early":proj(initial),
            "early_persist":np.repeat((initial@V.T)[:,None,:],2,axis=1),
            "direct_same_basis":np.stack([p@V.T for p in
                                         (fit_predict(x,y[:,i],z)[0] for i in range(2))],axis=1)}
    if swaps:
        result["swapped"]=proj(state[::-1])
    return result,dict(V=V,rho=rho,dual=dual,early_dual=early,state=state,early_state=initial)


def anchor(train,keep,score,strict):
    y=train[...,keep][...,score]
    mean=np.empty((2,2,y.shape[-1]))
    for a,t in np.ndindex(2,2):
        if strict and (a,t)==(1,1):
            continue
        mean[a,t]=y[:,1,a,t+1].mean(0)
    if strict:
        mean[1,1]=mean[0,1]+y[:,0,1,2].mean(0)-y[:,0,0,2].mean(0)
    return mean


def evaluation(actual,ref,xp,train_x,forecasts,weights):
    contrast=actual[:,1]-actual[:,0]
    expected=ref[1]-ref[0]
    err=contrast-expected
    raw={}
    joint={}
    for key,p in forecasts.items():
        e=expected+p-contrast
        endpoint=ref+xp[:,None,None,:]-train_x.mean(0)[None,None,None,:]+p[:,None]*np.array([-.5,.5])[None,:,None,None]
        raw[key]=dict(branch1=np.mean(e[:,0]**2,axis=-1),branch4=np.mean(e[:,1]**2,axis=-1),
                      branch_change=np.mean((e[:,1]-e[:,0])**2,axis=-1),
                      endpoint4=np.mean((endpoint[:,:,1]-actual[:,:,1])**2,axis=(1,2)))
    for k,w in weights.items():
        V,rho=w["V"],w["rho"]
        b=err@V
        optimum=(b[:,0]+rho*b[:,1])/(1+rho**2)
        p=np.stack((optimum@V.T,(optimum*rho)@V.T),axis=1)
        norm=np.sum(err**2,axis=(1,2))
        joint[k]=dict(separate_num=np.sum(b**2,axis=(1,2)),joint_num=norm-np.sum((err-p)**2,axis=(1,2)),den=norm)
    return raw,joint


def parse_args():
    return [Path(x) for x in sys.argv[1:]]


def run(panel,static_panel,out):
    names,platform,y,static,units,common=archive(panel,static_panel)
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for mode in ("donor","platform","route","swap"):
        held=list(combinations(range(len(y)),2)) if mode=="swap" else [(i,) for i in range(len(y))]
        for group in held:
            test=np.array(group)
            train=np.setdiff1d(np.arange(len(y)),test)
            if mode=="platform":
                train=train[platform[train]!=platform[test[0]]]
            keep,score,x,cube,valid,input_basis,ext=prepare(y[train],static,units,mode=="route")
            z=y[test][:,0,:,0][...,keep].mean(1)
            v,eigen=readout_spaces(x,cube,valid,ext)
            p=pooled(cube,valid)
            full,rank,W,dual=direct_rank(x,p,z)
            preds={"template":np.zeros_like(full),"direct_full":full,"direct_joint_rank2":rank}
            fitted={}
            for rep in ("raw","static_input"):
                u,w=(x,z) if rep=="raw" else (x@input_basis,z@input_basis)
                for kind,H in v.items():
                    model=rep+"_"+kind
                    current,fitted[model]=layer(cube,valid,H,u,w,p,mode=="swap")
                    preds.update({f"{model}_{m}":q for m,q in current.items()})
            base=anchor(y[train],keep,score,mode=="route")
            actual=y[test][:,1,:,1:][...,keep][...,score]
            results,oracles=evaluation(actual,base,z[:,score],x[:,score],preds,fitted)
            key=mode+"_"+"_".join(names[test])
            parts={k+"__"+a:b for k,w in fitted.items() for a,b in w.items()}
            np.savez_compressed(out/(key+".npz"),actual=actual,anchor=base,origin_delta=z[:,score]-x[:,score].mean(0),
                                genes=common[keep][score],train_names=names[train],test_names=names[test],
                                full_ridge_dual=dual,direct_projection=W,**parts,
                                **{"resid_"+k:s for k,s in preds.items()})
            rows.append(dict(key=key,mode=mode,held=names[test],train=names[train],positive=int(sum(eigen>1e-9)),
                             most_predictive_eigenvalues=eigen,results=results,oracles=oracles))
    summary={}
    for mode in ("donor","platform","route","swap"):
        rows_m=[r for r in rows if r["mode"]==mode]
        methods={}
        for model,metrics in rows_m[0]["results"].items():
            methods[model]={}
            for metric in metrics:
                per=[np.mean([r["results"][model][metric][i] for r in rows_m for i,s in enumerate(r["held"]) if s==u])
                     for u in names]
                methods[model][metric]=float(np.sqrt(np.mean(per)))
        oracle={}
        for model in rows_m[0]["oracles"]:
            values={name:np.sum([np.sum(r["oracles"][model][name]) for r in rows_m])
                    for name in ("joint_num","separate_num","den")}
            oracle[model]={name:float(values[name]/values["den"]) for name in ("joint_num","separate_num")}
        summary[mode]=dict(models=methods,oracle=oracle)
    def encode(x):
        if isinstance(x,(np.ndarray,np.generic)):
            return x.tolist()
        raise TypeError(type(x))
    (out/"scores.json").write_text(json.dumps(dict(summary=summary,folds=rows),default=encode,
                                               indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    run(*parse_args())
