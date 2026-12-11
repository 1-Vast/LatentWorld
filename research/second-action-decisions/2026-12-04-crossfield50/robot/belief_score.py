"""Score the frozen measured-state belief, preserving joint RNA outcomes per atom."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from filter import inputs


def score_belief(target, weights, atoms):
    # Multivariate energy score in the per-gene RMS distance used for evaluation.
    denominator=np.sqrt(target.size)
    distance=np.linalg.norm(atoms-target,axis=1)/denominator
    mean_term=weights@distance
    pair=cdist(atoms,atoms)/denominator
    value=mean_term-.5*weights@pair@weights
    independent=0.
    for j,w in enumerate(weights):
        independent+=w*(np.sqrt(np.mean((atoms[j]-target)**2))-
                        .5*(weights@np.sqrt(np.mean((atoms-atoms[j])**2,axis=1))))
    return value,float(abs(independent-value))


def main(root):
    summary={}
    for study in ("larry","cuomo","jerber"):
        x,m,y,g,_,splits=inputs(study)
        primary=np.load(root/"primary"/f"{study}-predictions.npz")
        strong=np.load(root/"strong"/f"{study}-predictions.npz")
        values={}; mean_check=[]; score_check=[]
        for f,(_,_,te) in enumerate(splits):
            s=np.load(root/"strong"/f"{study}-belief-{f}.npz")
            for i,k in enumerate(te):
                prior,post=s["prior"][i],s["posterior"][i]
                a=float(s["strength"])
                w=(1-a)*prior+a*post
                d=s["outcomes"]-prior@s["outcomes"]
                atoms=s["ref"][i]+d
                mean=w@atoms
                mean_check.append(abs(mean-strong["filter"][k]).max())
                comps={
                    "prior":(prior,atoms),
                    "posterior":(w,atoms),
                    "posterior_mean_prior_shape":(prior,mean+d),
                    "joint_direct_prior_shape":(prior,primary["joint_direct"][k]+d),
                    "mid_direct_prior_shape":(prior,primary["mid_direct"][k]+d),
                    "calibrated_direct_prior_shape":(prior,strong["observed_direct"][k]+d)
                }
                for method,(weights,templates) in comps.items():
                    result,err=score_belief(y[k],weights,templates);score_check.append(err)
                    values.setdefault(method,np.zeros(len(y)))[k]=result
        per={key:[float(arr[g==group].mean()) for group in np.unique(g)] for key,arr in values.items()}
        mu={key:float(np.mean(v)) for key,v in per.items()}
        diff=np.array(per["posterior"])-per["posterior_mean_prior_shape"]
        rng=np.random.default_rng(42)
        summary[study]=dict(energy=mu,posterior_shape_improves_groups=int((diff<-1e-9).sum()),
                   posterior_shape_paired_ci=np.quantile(rng.choice(diff,(10000,len(diff))).mean(1),[.025,.975]).tolist(),
                   per_group=per,max_numerical_score_error=max(score_check),
                   max_mean_reconstruction_error=float(max(mean_check)))
        assert max(mean_check+score_check)<1e-7
    (root/"probability.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
