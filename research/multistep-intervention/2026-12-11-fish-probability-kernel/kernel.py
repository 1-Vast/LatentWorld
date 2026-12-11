"""A same-cut probability flow for three FISH markers and two real suffixes."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import expit

from fish_joint import ACTION, HISTORY, read_cells, thresholds
from fish_midpoint import UNITS, verify_design

BITS=np.array(list(product((0,1), repeat=3)))
QREAD=(BITS[:,0]*BITS[:,1]+BITS[:,0]*BITS[:,2]+BITS[:,1]*BITS[:,2])/3
JREAD=np.column_stack([BITS[:,i]*BITS[:,j] for i,j in ((0,1),(0,2),(1,2))])
I=np.arange(8)
FLIP=I[:,None] ^ (1 << np.arange(2,-1,-1))
LOGIT=np.log(.25/.75)
REFERENCE=np.kron(np.kron(np.array([[.75,.25],[.25,.75]]), np.array([[.75,.25],[.25,.75]])),
                  np.array([[.75,.25],[.25,.75]]))


def smooth(p):
    return (1-8e-5)*p+1e-5


def product_law(p):
    marginal=p@BITS
    return np.prod(marginal[...,None,:]*BITS+(1-marginal[...,None,:])*(1-BITS),axis=-1)


def histograms(panel,t):
    out=np.zeros((len(UNITS),5,8))
    for (i,arm),data in panel.items():
        flags=(data[0]>t).astype(int)
        key=flags@np.array([4,2,1])
        out[i,arm]=np.bincount(key,minlength=8)/len(flags)
    return out


def product_kernel(up,down):
    kernels=[np.array([[1-p,p],[q,1-q]]) for p,q in zip(up,down)]
    return np.kron(np.kron(kernels[0],kernels[1]),kernels[2])


def direct_product(theta):
    return product_kernel(*expit(theta).reshape(2,3))


def generator(theta):
    rates=np.exp(theta[:6].reshape(2,3))
    a=theta[6] if len(theta)==7 else 0.
    other=BITS.sum(axis=1,keepdims=True)-BITS-1
    flips=rates[BITS,np.arange(3)]*np.exp(a*(1-2*BITS)*other)
    q=np.zeros((8,8))
    q[I[:,None],FLIP]=flips
    q[I,I]=-flips.sum(axis=1)
    return q


def independent_kernel(theta):
    up,down=np.exp(theta).reshape(2,3)
    total=up+down
    n=-np.expm1(-total)/total
    return product_kernel(up*n,down*n)


def fit_one(x,y,model):
    if model=="direct_product":
        build=direct_product
        start=np.full(6,LOGIT)
        bounds=[(-7,7)]*6
    elif model=="independent":
        build=independent_kernel
        start=np.full(6,np.log(.35))
        bounds=[(-6,3)]*6
    elif model=="coupled":
        build=lambda theta: expm(generator(theta))
        start=np.r_[np.full(6,np.log(.35)),0.]
        bounds=[(-6,3)]*6+[(-2,2)]
    else:
        raise ValueError(model)

    def loss(theta):
        kernel=build(theta)
        penalty=.05*np.mean((kernel-REFERENCE)**2)
        if model=="coupled":
            penalty+=.01*theta[-1]**2
        return -np.mean(np.sum(y*np.log(smooth(x@kernel)),axis=1))+penalty

    solved=minimize(loss,start,method="L-BFGS-B",bounds=bounds,options=dict(maxiter=350,ftol=1e-11,gtol=1e-7))
    if not solved.success:
        raise RuntimeError(solved.message)
    k=build(solved.x)
    if model=="direct_product":
        q=None
    else:
        q=generator(solved.x)
        np.testing.assert_allclose(expm(q),k,atol=5e-13,rtol=0)
    assert np.min(k)>=-1e-14
    np.testing.assert_allclose(k.sum(1),1,atol=1e-13,rtol=0)
    return k,dict(parameters=solved.x.tolist(),loss=float(solved.fun),generator=q)


def project(rows):
    u=-np.sort(-rows,axis=1)
    css=np.cumsum(u,axis=1)-1
    idx=np.arange(1,rows.shape[1]+1)
    count=np.sum(u-css/idx>0,axis=1)
    theta=css[np.arange(len(rows)),count-1]/count
    return np.maximum(rows-theta[:,None],0)


def euclidean2(a,b):
    return ((a[:,None]-b[None,:])**2).sum(-1)


def ridge_predict(x,y,z):
    mu=y.mean(0)
    width=max(float(np.median(euclidean2(x,x))),.02)
    k=np.exp(-euclidean2(x,x)/(2*width))
    pred=mu+np.exp(-euclidean2(z,x)/(2*width))@np.linalg.solve(k+.2*np.eye(len(x)),y-mu)
    return project(pred)


def forecasts(early,late,train,held,allowed):
    rows=np.array([(i,r) for i in train for r in allowed])
    u,rt=rows.T
    x=early[u,HISTORY[rt]]
    y=late[u,rt]
    actual=late[held]
    p=early[held].copy()
    prior=early[train].mean(0)
    output={"reference":np.empty_like(actual),"direct_kernel":np.empty_like(actual),
            "direct_product":np.empty_like(actual),"product_flow":np.empty_like(actual),
            "product_flow_marginal":np.empty_like(actual),"product_flow_open":np.empty_like(actual),
            "product_flow_marginal_refit":np.empty_like(actual),"coupled_flow":np.empty_like(actual),
            "coupled_flow_marginal":np.empty_like(actual),"coupled_flow_open":np.empty_like(actual),
            "anchor_direct":np.empty_like(actual),"anchor_product":np.empty_like(actual),
            "anchor_coupled":np.empty_like(actual)}
    fit={}
    for a in (0,1):
        m=ACTION[rt]==a
        targets=np.flatnonzero(ACTION==a)
        histories=HISTORY[targets]
        z=p[histories]
        anchor_x=[]
        anchor_y=[]
        xdev=[]
        ydev=[]
        for r in targets:
            same=rt==r
            output["reference"][r]=y[same if same.any() else m].mean(0)
            use=same if same.any() else m
            anchor_x.append(x[use].mean(0))
            anchor_y.append(y[use].mean(0))
            if same.any():
                xdev.extend(x[same]-anchor_x[-1])
                ydev.extend(y[same]-anchor_y[-1])
        xdev,ydev=np.asarray(xdev),np.asarray(ydev)
        anchor_x,anchor_y=np.asarray(anchor_x),np.asarray(anchor_y)
        coef=np.linalg.solve(xdev.T@xdev+len(xdev)*.02*np.eye(8),xdev.T@ydev)
        output["anchor_direct"][targets]=project(anchor_y+(z-anchor_x)@coef)
        fit[f"{a}_anchor"]={"input_mean":anchor_x,"target_mean":anchor_y,"direct_coef":coef}
        output["direct_kernel"][targets]=ridge_predict(x[m],y[m],z)
        for model,name in (("direct_product","direct_product"),("independent","product_flow"),("coupled","coupled_flow")):
            k,fit[f"{a}_{name}"]=fit_one(x[m],y[m],model)
            output[name][targets]=z@k
            if model=="direct_product":
                continue
            anchor_name="anchor_product" if model=="independent" else "anchor_coupled"
            ratio=(z@k+.01)/(anchor_x@k+.01)
            anchored=(anchor_y+.01)*ratio
            output[anchor_name][targets]=anchored/anchored.sum(1,keepdims=True)
            output[name+"_marginal"][targets]=product_law(z)@k
            output[name+"_open"][targets]=prior[histories]@k
            q=fit[f"{a}_{name}"]["generator"]
            half=expm(q/2)
            np.testing.assert_allclose((z@half)@half,output[name][targets],atol=2e-12,rtol=0)
        k,fit[f"{a}_product_marginal_refit"]=fit_one(product_law(x[m]),y[m],"independent")
        output["product_flow_marginal_refit"][targets]=product_law(z)@k
    return output,p,fit


def check(v):
    assert np.min(v)>=-1e-13
    np.testing.assert_allclose(np.sum(v,axis=-1),1,atol=1e-12,rtol=0)


def score(p,truth,early,other_cut):
    check(p)
    exp=p@QREAD
    y=truth@QREAD
    cov=lambda p: p@JREAD-(p@BITS)[:,[0,0,1]]*(p@BITS)[:,[1,2,2]]
    return {
        "B_mse":float(((exp[2]-exp[0])-(y[2]-y[0]))**2),
        "H_mse":float(((exp[2]-exp[1])-(y[2]-y[1]))**2),
        "cov_mse":float(np.mean((cov(p)-cov(truth))**2)),
        "distribution_mse":float(np.mean((p-truth)**2)),
        "cross_entropy":float(-np.mean(np.sum(truth*np.log(smooth(p)),axis=1))),
        "change_mse":float(np.mean(((exp-early[HISTORY]@QREAD)-(y-other_cut[HISTORY]@QREAD))**2)),
        "route_mse":np.mean((p-truth)**2,axis=1),
    }


def average(records):
    models={}
    for key in records[0]["scores"]:
        m=records[0]["scores"][key]
        for k in m:
            per_unit=[np.mean([v["scores"][key][k] for v in records if v["held"]==u],axis=0) for u in UNITS]
            observed=np.mean(per_unit,axis=0)
            models.setdefault(key,{})[k.removesuffix("_mse")+"_rmse" if k.endswith("mse") else k]=np.sqrt(observed) if k.endswith("mse") else observed
    return models


def main(workbook,audit,out):
    verify_design(workbook,json.loads(audit.read_text(encoding="utf-8")))
    panels,k,_=read_cells(workbook)
    out.mkdir(exist_ok=True,parents=True)
    all_folds=[]
    for visible,other in (("all","all"),("A","B"),("B","A")):
        for held,u in enumerate(UNITS):
            train=np.arange(len(UNITS))[np.arange(len(UNITS))!=held]
            t=thresholds(panels[visible],train)
            data=histograms(panels[visible],t)
            target=histograms(panels[other],t)
            for mode,routes in (("full",(0,1,2)),("hold_D_T",(0,1)),("hold_V_T",(0,2))):
                pred,p,fit=forecasts(data[:,:2],target[:,2:],train,held,routes)
                scores={name:score(x,target[held,2:],p,target[held,:2]) for name,x in pred.items()}
                all_folds.append(dict(held=u,visible=visible,split=mode,routes=routes,threshold=t,cut=p,
                                      target=target[held,2:],cut_score=target[held,:2],
                                      forecasts=pred,weights=fit,scores=scores))
    scores={}
    for split in ("full","hold_D_T","hold_V_T"):
        scores[split]={e:average([r for r in all_folds if r["split"]==split and
                                 (r["visible"]=="all")== (e=="all")]) for e in ("all","matched")}
    pack=dict(half_cells=k,units=[int(u) for u in UNITS],scores=scores,
              fold_scores=[{k:r[k] for k in ("held","visible","split","scores")} for r in all_folds])
    def encode(v):
        if isinstance(v,(np.ndarray,np.generic)):
            return v.tolist()
        raise TypeError(type(v))
    (out/"scores.json").write_text(json.dumps(pack,indent=2,default=encode,allow_nan=False)+"\n",encoding="utf-8")
    (out/"predictions.json").write_text(json.dumps(all_folds,default=encode,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:]))
