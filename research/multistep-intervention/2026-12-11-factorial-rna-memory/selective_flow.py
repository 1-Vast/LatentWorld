"""Shrink optional history-by-action effects before learning a shared RNA subspace."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from factorial_flow import CODE, index_cells, losses, rollout

SCALE = np.array([0.,.03,.1,.3,1.,3.])


def posterior(observed, variance):
    variances = np.maximum(variance,1e-9)[:,None]+SCALE[None,:]**2
    loglike = -.5*(np.log(variances)+(observed[:,None]**2)/variances)
    pi = np.ones(len(SCALE))/len(SCALE)
    # Shared mixture weights borrow information across genes on the training set only.
    for _ in range(120):
        joint = loglike+np.log(np.maximum(pi,1.e-15))
        probs = np.exp(joint-logsumexp(joint,axis=1,keepdims=True))
        new = probs.mean(0)
        if max(abs(new-pi))<1.e-6:
            pi=new
            break
        pi=new
    joint=loglike+np.log(np.maximum(pi,1e-15))
    probs=np.exp(joint-logsumexp(joint,axis=1,keepdims=True))
    return observed*np.sum(probs*(SCALE[None,:]**2/variances),axis=1),pi


def fit(y,train,paired):
    # train rows are four arms x calibration blocks.
    x=y[train]
    mean=x.mean(1)
    score=np.flatnonzero((mean.max(0)>np.log(2)) & np.isfinite(x).all(axis=(0,1)))
    x=x[:,:,score]; mean=mean[:,score]
    g,H,A,J=CODE.T@mean/4
    n=x.shape[1]
    effects=CODE.T@np.swapaxes(x,0,1)/4
    if paired:
        noise=effects[:,1:,:].var(0,ddof=1)/n
        df=n-1
    else:
        noise=np.broadcast_to(x.var(axis=1,ddof=1).sum(0)/(16*n),(3,len(score))).copy()
        df=4*(n-1)
    # Moderate gene-level noise by pooled mean within training abundance deciles.
    moderate=noise.copy()
    for idx in np.array_split(np.argsort(g,kind="stable"),10):
        moderate[:,idx]=(df*noise[:,idx]+8*noise[:,idx].mean(1)[:,None])/(df+8)
    coef=np.stack([H,A,J]); squared=np.sum(coef**2,axis=1)
    rate=np.clip(1-noise.sum(1)/np.maximum(squared,1e-20),0,1)
    base=coef*rate[:,None]
    post,pi=posterior(J,moderate[2])
    coefs={"zero":np.stack([base[0],base[1],np.zeros_like(J)]),"global":base,
           "local":np.stack([base[0],base[1],post])}
    result=dict(score=score,g=g,raw_coef=coef,rates=rate,noise=noise[2],moderated=moderate[2],pi=pi)
    for name,values in coefs.items():
        result["coef_"+name]=values
        result["direct_"+name]=CODE@np.vstack([g,values])
        D=np.linalg.svd(values*np.array([[1.],[1.],[2.]]),full_matrices=False)[2][:2].T
        cut,pred,_=rollout(g,values,D)
        result["D_"+name]=D; result["cut_"+name]=cut; result["flow_"+name]=pred
    return result


def main(panel,out,paired):
    out.mkdir(parents=True,exist_ok=True)
    with np.load(panel,allow_pickle=False) as f:
        y=np.asarray(f["expression"],float);ids=f["gene"].astype(str);u=f["unit"].astype(str)
        h=f["history"].astype(int);a=f["suffix"].astype(int)
    arm=2*h+a; by_arm=[np.flatnonzero(arm==i) for i in range(4)]
    if paired: selections=list(index_cells(u,h,a).values())
    else:
        assert all(len(x)==3 for x in by_arm)
        selections=list(product(*by_arm))
    totals={}; unit_scores={}; marker_scores={}; summary_fits=[]
    for j,picks in enumerate(selections):
        tr=np.array([sorted(set(rows)-{test},key=lambda r:u[r]) for rows,test in zip(by_arm,picks)])
        if paired:assert np.all(u[tr]==u[tr][0]) and len(set(u[picks]))==1
        fitdata=fit(y,tr,paired); score=fitdata["score"]; truth=y[np.ix_(picks,score)]
        result={}
        for name in ("zero","global","local"):
            for head in ("flow","direct"):
                key=head+"_"+name
                v=fitdata[key]
                risk=losses(truth,v)
                result[key]={k:float(z) for k,z in risk.items()}
                for k,z in risk.items():totals.setdefault((key,k),[]).append(float(z))
                for gene in ("ZBTB16","FKBP5"):
                    idx=np.flatnonzero(ids[score]==gene)
                    if len(idx):
                        err=CODE[:,3]@(v[:,idx.item()]-truth[:,idx.item()])
                        marker_scores.setdefault((gene,key),[]).append(float(err*err))
        summary_fits.append(dict(j=j,n=len(score),pi=fitdata["pi"].tolist()))
        if paired:unit_scores[str(u[picks[0]])]=result
        np.savez_compressed(out/f"split_{j}.npz",train=tr,test=np.array(picks),truth=truth,**fitdata)
    macro={}
    for (k,s),v in totals.items():macro.setdefault(k,{})[s]=float(np.sqrt(np.mean(v)))
    markers={}
    for (g,k),v in marker_scores.items():markers.setdefault(g,{})[k]=dict(n=len(v),double_rmse=float(np.sqrt(np.mean(v))))
    summary=dict(splits=len(selections),paired=paired,macro_rmse=macro,by_paired_unit_mse=unit_scores,
                 marker_double_rmse=markers,mean_fitted_prior_weights=np.mean([f["pi"] for f in summary_fits],0).tolist(),
                 scale_grid=SCALE.tolist(),n_features_range=[min(f["n"] for f in summary_fits),max(f["n"] for f in summary_fits)])
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("panel","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--paired",action="store_true")
    main(**vars(p.parse_args()))

