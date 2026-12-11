"""Evaluate all held-libraries selections in unpaired four-cell experiments."""
import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path

import numpy as np

from factorial_flow import CODE, losses, rollout


def compare(panel,out):
    out.mkdir(parents=True,exist_ok=True)
    with np.load(panel,allow_pickle=False) as f:
        y=np.array(f["expression"],dtype=float)
        groups=2*f["history"].astype(int)+f["suffix"].astype(int)
        genes=f["gene"].astype(str)
    rr=[np.flatnonzero(groups==i) for i in range(4)]
    if any(len(r)!=3 for r in rr):raise ValueError("Exactly three unpaired libraries per cell required")
    totals={}; subsets={}; attention={}; records=[]
    for picks in itertools.product(*rr):
        train=np.array([[r for r in arm if r!=held] for arm,held in zip(rr,picks)])
        train_y=y[train]
        mean=train_y.mean(1)
        for label,mask in (("baseline",mean[0]>np.log(2)),("any_arm",mean.max(0)>np.log(2))):
            mask=mask & np.isfinite(train_y).all(axis=(0,1)); score=np.flatnonzero(mask)
            rows=train_y[:,:,score]
            g,H,A,J=CODE.T@rows.mean(1)/4
            coef=np.stack([H,A,J])
            # Distinct animals/flasks in different arms; no covariance across arm means.
            noise=rows.var(axis=1,ddof=1).sum(axis=(0,1))/(16*rows.shape[1])
            lam=np.clip(1-noise/np.maximum(np.square(coef).sum(1),1e-20),0.,1.)
            truth=y[np.ix_(picks,score)]
            forecasts=dict(full=CODE@np.vstack([g,coef]),add=CODE@np.vstack([g,H,A,np.zeros_like(J)]))
            for n in (1,4):
                for stem,cf in (("pred",coef),("shrink",coef*lam[:,None])):
                    D=np.linalg.svd(cf*np.array([[1.],[1.],[np.sqrt(n)]]),full_matrices=False)[2][:2].T
                    cut,pred,merged=rollout(g,cf,D)
                    forecasts[stem+str(n)]=pred
                    if n==4 and stem=="pred":forecasts["merge"]=merged
            forecasts["shrinkdirect"]=CODE@np.vstack([g,coef*lam[:,None]])
            for name,pred in forecasts.items():
                for k,v in losses(truth,pred).items():totals.setdefault((label,name,k),[]).append(v)
            # Identify potential responses on independent training-only arms, then score held RNA.
            jsignal=J**2-rows.var(axis=1,ddof=1).sum(axis=0)/(16*rows.shape[1])
            top=np.argsort(-jsignal,kind="stable")[:max(1,len(score)//100)]
            obs=(CODE.T@truth/4)[3]
            for name,pred in forecasts.items():
                target=(CODE.T@pred/4)[3]
                subsets.setdefault((label,name),[]).append(np.mean((4*(target[top]-obs[top]))**2))
            entry=dict(picks=list(map(int,picks)),axis=label,n=len(score),rates=list(map(float,lam)))
            records.append(entry)
            for name in ("ZBTB16","FKBP5"):
                idx=np.flatnonzero(genes==name)
                if len(idx)==1:
                    geneid=idx.item(); visible=bool(mask[geneid])
                    Jtruth=(CODE.T@y[list(picks),geneid]/4)[3]
                    Jtrain=(CODE.T@mean[:,geneid]/4)[3]
                    attention.setdefault(name,dict(in_mask={},test=[],train=[]))
                    attention[name]["in_mask"].setdefault(label,[]).append(visible)
                    if label=="any_arm":
                        attention[name]["test"].append(float(4*Jtruth))
                        attention[name]["train"].append(float(4*Jtrain))
    # The full readouts can be recreated from per-split train row identifiers and the panel.
    measurements={}
    for key,v in totals.items():
        axis,method,metric=key
        measurements.setdefault(axis,{}).setdefault(method,{})[metric]=float(np.sqrt(np.mean(v)))
    for (axis,method),v in subsets.items():measurements[axis][method]["top1pct_double_difference"]=float(np.sqrt(np.mean(v)))
    markers={}
    for name,t in attention.items():
        obs=np.array(t["test"]); fitted=np.array(t["train"])
        markers[name]=dict(training_support_folds={k:sum(v) for k,v in t["in_mask"].items()},
                           observed_mean_signed_double_difference=float(obs.mean()),held_zero_rmse=float(np.mean(obs**2)**.5),
                           held_train_template_rmse=float(np.mean((fitted-obs)**2)**.5))
    result=dict(panel_sha256=sha256(panel.read_bytes()).hexdigest(),selections=len(list(itertools.product(*rr))),
      balanced_selections_are_reuses=True,macro_rmse=measurements,markers=markers,
      average_train_shrink={k:np.mean([r["rates"] for r in records if r["axis"]==k],0).tolist() for k in measurements})
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (out/"train_splits.json").write_text(json.dumps(records,indent=1)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("panel","out"):p.add_argument("--"+k,type=Path,required=True)
    compare(**vars(p.parse_args()))

