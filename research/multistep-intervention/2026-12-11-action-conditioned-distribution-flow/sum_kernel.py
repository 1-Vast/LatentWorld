"""A shared conservative action field over ordered program bins."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.optimize import least_squares, isotonic_regression
from sum_flow import load_panel, cutpoints, cdf, fit_methods


AXES = 5
CDF = np.triu(np.ones((4,4)))[:,:3]
ADJ = [(i,j) for i in range(4) for j in range(4) if abs(i-j)==1]


def bins(f):
    f=np.asarray(f).reshape(-1,AXES,3)
    return np.diff(f,axis=-1,prepend=0.,append=1.)


def field_parts(kind):
    if kind=="relax":
        return np.stack([np.ones((4,1))@np.eye(4)[i:i+1]-np.eye(4) for i in range(4)])
    out=np.zeros((6,4,4))
    for k,(i,j) in enumerate(ADJ):
        out[k,i,j],out[k,i,i]=1.,-1.
    return out


def train_kernel(x, target, kind, strength, pair_loss):
    # x and target contain donor-pair x history x 4 mass or x 3 response CDF.
    parts=field_parts(kind)
    nparam=len(parts)
    scale=np.sqrt(x.shape[0]*x.shape[1]*3)
    def features(res):
        block=res.reshape(-1,res.shape[-1])/scale
        if pair_loss:
            centered=(res-res.mean(axis=1,keepdims=True)).reshape(-1,res.shape[-1])/scale
            block=np.concatenate([block,centered])/np.sqrt(2.)
        return block
    reg=np.sqrt(strength/nparam)
    eye=np.eye(4)
    def evaluate(rates, deriv):
        generator=np.einsum("k,kij->ij",rates,parts)
        if deriv:
            ds=parts if kind=="signed" else np.stack([expm_frechet(generator,e,compute_expm=False) for e in parts])
            slopes=np.einsum("...i,kij,jc->...ck",x,ds,CDF)
            return np.concatenate([features(slopes),reg*np.eye(nparam)])
        matrix=eye+generator if kind=="signed" else expm(generator)
        res=(x@(matrix-eye)@CDF-target)[...,None]
        return np.concatenate([features(res).ravel(),reg*rates])
    bounds=(-np.inf,np.inf) if kind=="signed" else (0.,np.inf)
    fit=least_squares(lambda r:evaluate(r,False),np.full(nparam,.15),bounds=bounds,
                      jac=lambda r:evaluate(r,True),ftol=1e-9,gtol=1e-9,xtol=1e-9,max_nfev=180)
    if not fit.success:
        raise RuntimeError(f"Kernel fit did not converge: {fit.message}")
    q=np.einsum("k,kij->ij",fit.x,parts)
    return (eye+q if kind=="signed" else expm(q)),q


def panel(cells,ds,cuts,full):
    # Callers pass only training donors and the legal positive arms.
    x=np.stack([[cdf(cells[d,h,0][1],cuts) for h in range(6)] for d in ds])
    plus=np.stack([[cdf(cells[d,h,1][1],cuts) for h in full] for d in ds])
    return bins(x).reshape(len(ds),6,AXES,4), (plus-x[:,full]).reshape(len(ds),len(full),AXES,3)


CONFIG={
    "ordered_cross":("ordered",.001,True,True),
    "ordered_nobranch":("ordered",.001,False,True),
    "ordered_same":("ordered",.001,True,False),
    "signed_direct":("signed",.001,True,True),
    "common_relax":("relax",.001,True,True),
    "ordered_weak":("ordered",.0001,True,True),
    "ordered_strong":("ordered",.01,True,True)}


def fit(x,delta,full,config):
    kind,penalty,pair,cross=config
    input_x=x[:,full]
    if cross and len(x)==2:
        input_x=input_x[::-1]
    elif cross and len(x)>2:
        raise ValueError("Explicit distinct donor pairs required")
    models=[train_kernel(input_x[:,:,j],delta[:,:,j],kind,penalty,pair) for j in range(AXES)]
    return np.stack([k for k,_ in models]),np.stack([q for _,q in models])


def advance(x,kernels):
    return np.einsum("...gi,gij->...gj",x,kernels)


def read(p):
    return (p@CDF).reshape(*p.shape[:-2], AXES*3)


def valid(f):
    shape=f.shape
    return np.stack([np.clip(isotonic_regression(row).x,0,1) for row in f.reshape(-1,3)]).reshape(shape)


def summarize(records,methods,donors):
    report={}
    for phase in set(r[0] for r in records):
        report[phase]={}
        for j,m in enumerate(methods):
            def metrics(rows):
                y=np.stack([r[3] for r in rows]);p=np.stack([r[4][j] for r in rows])
                diff=y[:,0]-y[:,1]; pred=p[:,0]-p[:,1]
                den=np.sqrt(np.mean(diff**2)*np.mean(pred**2))
                return dict(double_rmse=np.sqrt(np.mean((diff-pred)**2)),branch_rmse=np.sqrt(np.mean((y-p)**2)),
                            cosine=float(np.mean(diff*pred)/den) if den>1e-14 else None)
            selected=[r for r in records if r[0]==phase]
            report[phase][m]=dict(overall=metrics(selected),by_donor={str(lbl):metrics([r for r in selected if r[1]==d])
                                           for d,lbl in enumerate(donors)})
    return report


def run(path,out):
    donors,histories,cells=load_panel(path)
    out.mkdir(exist_ok=True,parents=True)
    weights=out/"weights"
    weights.mkdir(exist_ok=True)
    methods=list(CONFIG)+["signed_projected","common_effect","zero","direct_rbf","prior_future","swap_history","schedule"]
    cache,rows={},[]
    for d in range(3):
        ds=[i for i in range(3) if i!=d]
        for pair in combinations(range(6),2):
            for phase in ("blocked","seen"):
                full=tuple(h for h in range(6) if phase=="seen" or h not in pair)
                key=d,full
                if key not in cache:
                    cuts=cutpoints(cells,ds,full)
                    x,delta=panel(cells,ds,cuts,full)
                    mid=x.mean(0)
                    # Frozen training reference initialized once per history.
                    old=fit_methods(read(mid),delta.mean(0).reshape(len(full),15),full)
                    pred={}
                    params={}
                    for name,conf in CONFIG.items():
                        k,q=fit(x,delta,full,conf)
                        end=read(advance(mid,k))
                        pred[name]=end-read(mid)
                        params[name+"_matrix"],params[name+"_Q"]=k,q
                        if name=="signed_direct":
                            pred["signed_projected"]=valid(end)-read(mid)
                        else:
                            assert np.min(k)>-1e-10
                            np.testing.assert_allclose(k.sum(-1),1,atol=1e-11)
                    pred["zero"]=np.zeros((6,15))
                    pred["common_effect"]=np.tile(delta.mean((0,1)).ravel(),(6,1))
                    pred["schedule"]=np.stack([delta[:,full.index(h)].mean(0).ravel() if h in full else
                                                pred["common_effect"][h] for h in range(6)])
                    for name,ref in (("direct_rbf","direct_rbf"),("prior_future","flow_future")):
                        pred[name]=np.stack([old[ref].branch(f) for f in read(mid)])
                    cache[key]=cuts,pred
                    np.savez_compressed(weights/("_".join(map(str,[d,*full]))+".npz"),mid=mid,cuts=cuts,full=full,
                                        donors=ds,train_start=x,train_delta=delta,**params)
                cuts,pred=cache[key]
                truth=np.stack([cdf(cells[d,h,1][1],cuts)-cdf(cells[d,h,0][1],cuts) for h in pair])
                answers=np.stack([pred["ordered_cross"][list(pair)[::-1]] if m=="swap_history" else pred[m][list(pair)] for m in methods])
                rows.append((phase,d,pair,truth,answers))
    for name,a in zip(("phase","donor","pair","truth","pred"),zip(*rows)):
        cache[name]=np.stack(a)
    np.savez_compressed(out/"folds.npz",methods=methods,donors=donors,histories=histories,
                        **{name:cache[name] for name in ("phase","donor","pair","truth","pred")})
    report=summarize(rows,methods,donors)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.panel,a.out)
