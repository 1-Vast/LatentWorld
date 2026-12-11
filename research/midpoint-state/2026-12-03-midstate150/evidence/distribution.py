"""Exploratory posterior propagation with a frozen teacher and train-only LOO errors."""
import argparse
import itertools
import json
import pickle
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np


def integrate(fold,w,opening):
    from adapter import specifications,KernelFit
    point=fold.base(opening)
    results={k:point.copy() for k in ("point","uniform","local","local_fixed_reference")}
    train=fold.xm
    x=fold.x[train];m=fold.m[train]
    scale=np.maximum(x.std(0),.1)
    def distances(a,b):
        return (((a[:,None]-b[None])/scale)**2).mean(-1)
    train_dist=distances(x,x)
    bw=max(np.median(train_dist[np.triu_indices(len(train),1)]),1e-6)
    near=np.exp(-.5*distances(opening,x)/bw)
    near=.5*(near/np.maximum(near.sum(1,keepdims=True),1e-30))+.5/len(x)
    half=np.full_like(near,1/len(x))
    residual_cache={}
    for weight,spec in zip(w,specifications()):
        if not weight:continue
        model=fold.candidate(spec)
        ix,teacher,first=model["ix"],model["teacher"],model["first"]
        kind=first.kind
        if kind not in residual_cache:
            err=[]
            for j in range(len(x)):
                keep=np.arange(len(x))!=j
                forecast=KernelFit(x[keep],m[keep],1,kind)(x[j:j+1])[0] if keep.sum()>1 else m[keep][0]
                err.append(m[j]-forecast)
            residual_cache[kind]=np.array(err)
        eps=residual_cache[kind][:,ix]
        pred=first(opening)[:,ix];mu=fold.mu[ix]
        point_contrast=teacher(pred)-teacher(mu[None])
        results["point"]+=weight*point_contrast
        for name,prob in (("uniform",half),("local",near)):
            for j,p in enumerate(prob):
                noise=eps-(p@eps)[None]
                effect=p@(teacher(pred[j]+noise)-teacher(mu+noise))
                results[name][j]+=weight*effect
                if name=="local":
                    common_noise=eps-eps.mean(0,keepdims=True)
                    common=teacher(mu+common_noise).mean(0)
                    results["local_fixed_reference"][j]+=weight*(p@teacher(pred[j]+noise)-common)
        # For an affine teacher this equality holds for any centered residual distribution.
        if teacher.kind=="linear":
            jitter=eps-eps.mean(0,keepdims=True)
            expected=(teacher(pred[:1]+jitter)-teacher(mu+jitter)).mean(0)
            np.testing.assert_allclose(expected,point_contrast[0],atol=1e-9)
    return results


def main(root,out):
    sys.path.insert(0,str(root))
    records=defaultdict(lambda:defaultdict(list))
    menus=json.loads((root/"menus.json").read_text())
    for idx,q in enumerate(itertools.combinations(range(6),2)):
        with (root/"weights"/f"lung{idx}.pkl").open("rb") as file:
            fold,(w,_),cols=pickle.load(file)
        saved=np.load(root/"predictions"/f"lung{idx}.npz")
        predictions=integrate(fold,w,fold.x[list(q)])
        np.testing.assert_allclose(predictions["point"],saved["open"],atol=1e-9)
        predictions.update(common=saved["common"],direct=saved["direct"],skip=saved["skip"])
        for j,unit in enumerate(q):
            arm_scores=defaultdict(dict)
            for menu,g,action,val in menus:
                if g==unit:arm_scores[menu][action]=val
            for menu,actions in arm_scores.items():
                pairs=list(itertools.combinations(sorted(actions),2))
                if not pairs:continue
                a,b=np.array(pairs).T
                y=np.array([actions[aa]-actions[bb] for aa,bb in pairs])
                for name,p in predictions.items():
                    rmse=float(np.sqrt(np.mean((p[j,a]-p[j,b]-y)**2)))
                    records[name][(unit,menu)].append(rmse)
    metrics={}
    for name,by in records.items():
        metrics[name]=[float(np.mean([np.mean(v) for (u,_),v in by.items() if u==i])) for i in range(6)]
    out.write_text(json.dumps(dict(per_line=metrics,mean={k:np.mean(v) for k,v in metrics.items()},
        n_lines=6,n_menus=len(next(iter(records.values()))),
        limit="Training leave-one-origin-out errors approximate a conditional midstate distribution. They include estimator and batch error. Post-hoc test on previously used lines. Metric is line-macro mean of within-menu branch RMSE."),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.archive,a.out)
