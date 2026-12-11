"""Verify source labels, preserved states, expectation identities and leave-out behavior."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax, ndtri
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from filter import DATA, LARRY, inputs, run_fold
import anchor


def geometric_median(y,w):
    center=w@y
    for _ in range(1000):
        previous=center
        weights=w/np.linalg.norm(y-center,axis=1).clip(1e-10)
        center=(weights/weights.sum())@y
        if np.linalg.norm(center-previous)<1e-10:
            break
    return center


def check_tower(state):
    # The categorical analogue provides a truly finite, exact enumeration.
    p=state["prior"][0]; c=state["centers"]; y=state["outcomes"]
    var=float(state["width"])*float(state["bandwidth"])
    d=cdist(c,c,"sqeuclidean")
    transition=softmax(-d/(2*var),axis=1)
    joint=p[:,None]*transition
    prob=joint.sum(0)
    all_posterior=joint.T/prob[:,None]
    finite_max=float(np.max(np.abs((prob@all_posterior-p)@y)))
    # Independently integrate the actual continuous mixture with randomized
    # low-discrepancy samples; sampling noise is measured across scrambles.
    estimates=[];infos=[]
    for seed in range(8):
        uu=qmc.Sobol(c.shape[1]+1,scramble=True,seed=seed+423).random_base2(12)
        which=np.searchsorted(np.cumsum(p),uu[:,0],side="right").clip(max=len(p)-1)
        draws=c[which]+np.sqrt(var)*ndtri(uu[:,1:].clip(1e-12,1-1e-12))
        post=softmax(np.log(p)-cdist(draws,c,"sqeuclidean")/(2*var),axis=1)
        shifts=(post-p)@y
        estimates.append(shifts.mean(0))
        infos.append((shifts**2).mean())
    qbar=(p@c)[None,:]
    plug=(softmax(np.log(p)-cdist(qbar,c,"sqeuclidean")/(2*var),axis=1)-p)@y
    return dict(discrete_error=finite_max,qmc_rms=float(np.sqrt((np.mean(estimates,0)**2).mean())),
                scramble_se_rms=float(np.sqrt(np.var(estimates,axis=0,ddof=1).mean()/len(estimates))),
                plug_mean_rms=float(np.sqrt((plug**2).mean())), model_value=float(np.mean(infos)))


def main(root):
    counts=0; largest=0.; results={}
    for a,b in (("primary","replay"),("strong","strong-replay")):
        for f in sorted((root/a).glob("*.npz")):
            left,right=np.load(f),np.load(root/b/f.name)
            assert left.files==right.files
            for k in left.files:
                assert np.array_equal(left[k],right[k]);counts+=1
        assert (root/a/"result.json").read_bytes()==(root/b/"result.json").read_bytes()
    for study in ("larry","cuomo","jerber"):
        data=inputs(study);x,m,y,groups,donors,splits=data
        if study=="larry":
            source=np.load(LARRY)
            yes=np.flatnonzero((source["count"]>0).all(1))
            target=[]
            for clone in yes:
                obs=source["values"].astype(np.float64);grp=source["group"]==clone
                target.append(obs[grp&(source["stage"]==3)].mean(0)-obs[grp&(source["stage"]==4)].mean(0))
            target=np.array(target)
        else:
            target=np.load(DATA/(study+".npz"))["full"][:,-1]
        source_diff=float(abs(y-target).max())
        assert source_diff<1e-5
        src_groups=np.unique(groups); independent_scores=0; discrepancies=[]
        for which in ("primary","strong"):
            pred=np.load(root/which/f"{study}-predictions.npz")
            reported=json.loads((root/which/"result.json").read_text())[study]["group_rmse"]
            for name in pred.files:
                for j,g in enumerate(src_groups):
                    rows=groups==g
                    rmse=np.linalg.norm(target[rows]-pred[name][rows])/np.sqrt(target[rows].size)
                    discrepancies.append(abs(rmse-reported[name][j]));independent_scores+=1
        largest=max(largest,max(discrepancies))
        gi=np.empty_like(y); rows=[]; reload_max=[];poison=[]; gains=[];grams=[]
        for fold,(tr,va,te) in enumerate(splits):
            _,inv,count=np.unique(groups[tr],return_counts=True,return_inverse=True)
            w=1/count[inv];w/=w.sum()
            gi[te]=geometric_median(y[tr],w)
            state=np.load(root/"strong"/f"{study}-belief-{fold}.npz")
            base=state["ref"]
            belief_update=(state["posterior"]-state["prior"])@state["outcomes"]
            delta=state["strength"]*belief_update
            pred=np.load(root/"strong"/f"{study}-predictions.npz")
            reload_max.append(float(abs(base+delta-pred["filter"][te]).max()))
            before=(y[te]-base)**2
            after=(y[te]-base-delta)**2
            gains.append(float((before-after).mean()))
            rows.append(check_tower(state))
            for call,name in ((run_fold,"primary"),(anchor.run,"strong")):
                output=call(study,data,fold,poison=True)[0]
                ref=np.load(root/name/f"{study}-predictions.npz")
                for k,v in output.items():
                    poison.append(float(abs(v-ref[k][te]).max()))
            assert not set(groups[te])&set(groups[tr])
            assert not set(donors[te])&set(donors[tr])
        robust=[float(np.sqrt(((target[groups==g]-gi[groups==g])**2).mean())) for g in src_groups]
        results[study]=dict(source_label_error=source_diff,primary_group_scores=independent_scores,
             rmse_recovery_max=max(discrepancies),strong_prediction_reload=max(reload_max),
             test_outcome_poison_max=max(poison),robust_center_rmse=np.mean(robust),
             fold_tower=rows,fold_observed_mse_reduction=gains)
        assert max(reload_max+poison)<1e-5
    (root/"verification.json").write_text(json.dumps(dict(identical_arrays=counts,
                      max_score_delta=largest,by_study=results),indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
