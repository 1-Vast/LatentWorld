"""Verify saved state reuse and matched donor contrasts in the natural panels."""
import json
from pathlib import Path
import sys
from itertools import combinations

import numpy as np

from joint_encoder import balance


ARMS=("none","progress","template","geometry","residual")


def connected_components(pool,donor):
    groups=[{p} for p in sorted(set(pool))]
    for d in sorted(set(donor)):
        given=set(pool[donor==d])
        join=[v for v in groups if v & given]
        if len(join)>1:
            groups=[v for v in groups if v not in join]+[set.union(*join)]
    return sorted([sorted(v) for v in groups])


def differences(z):
    held=z["split"]=="test"
    indices=np.flatnonzero(held)
    pool,donor,time,h1,h2=(z[k] for k in ("pool","donor","time","first_hours","second_hours"))
    strata={}
    for i in indices:
        strata.setdefault((pool[i],time[i],h1[i],h2[i]),[]).append(i)
    y=z["truth"]
    cut=z["real_cut"]
    details={}
    for name in (*ARMS,"stage_mean"):
        err=np.zeros_like(y) if name=="stage_mean" else z[name+"_open"]
        mid=np.zeros_like(cut) if name=="stage_mean" else z[name+"_mid"]
        ev=y-err
        dv=(y-cut)-(err-mid)
        score={p:[] for p in sorted(set(pool[held]))}
        for key,v in strata.items():
            ids=np.array(v)
            d=sorted(set(donor[ids]))
            if len(d)<2:
                continue
            averaged=[np.stack([A[ids[donor[ids]==tag]].mean(0) for tag in d]) for A in (ev,dv)]
            one=np.mean([np.mean((averaged[0][a]-averaged[0][b])**2) for a,b in combinations(range(len(d)),2)])
            two=np.mean([np.mean((averaged[1][a]-averaged[1][b])**2) for a,b in combinations(range(len(d)),2)])
            score[key[0]].append((one,two,len(d)))
        by_pool={p:dict(endpoint=float(np.sqrt(np.mean([v[0] for v in g]))),
                        change=float(np.sqrt(np.mean([v[1] for v in g]))),eligible_strata=len(g),
                        donor_times=int(sum(v[2] for v in g))) for p,g in score.items() if g}
        details[name]=dict(by_pool=by_pool,
                           endpoint=float(np.sqrt(np.mean([v["endpoint"]**2 for v in by_pool.values()]))),
                           change=float(np.sqrt(np.mean([v["change"]**2 for v in by_pool.values()]))))
    return details,connected_components(pool[held],donor[held]),len(set(donor[held]))


def natural(folder):
    original=json.loads((folder/"scores.json").read_text())
    checks=[]
    result={}
    replayed=0
    for budget,info in original["budgets"].items():
        with np.load(folder/(budget+".npz")) as z:
            i=z["split"]=="test"
            w=balance(z["pool"][i],z["donor"][i])
            dt1=z["first_hours"][:,None]/24
            dt2=z["second_hours"][:,None]/24
            for m in ARMS:
                r=np.exp(z[m+"_rates"])
                start,mid=z[m+"_origin"],z[m+"_middle"]
                np.testing.assert_allclose(start*np.exp(-dt1*r),mid,atol=1e-12,rtol=0)
                prediction=(mid*np.exp(-dt2*r))@z[m+"_reader"]
                np.testing.assert_allclose(prediction,z[m+"_open"],atol=1e-12,rtol=0)
                replayed+=len(mid)
                main=(prediction-z["truth"])[i]
                actual=(prediction-z[m+"_mid"]-z["truth"]+z["real_cut"])[i]
                for a,e in (("open",main),("open_change",actual)):
                    checks.append(abs(np.sqrt(w@np.mean(e**2,axis=1))-info["scores"][m]["test"]["all"][a]))
            stats,cluster,people=differences(z)
            result[budget]=dict(matched_donor_contrasts=stats,held_components=cluster,held_canonical_donors=people)
    maximum=float(max(checks))
    assert maximum<1e-12
    return dict(checked_scores=len(checks),replayed_states=replayed,max_error=maximum,budgets=result)


def actions(folder):
    outcome=json.loads((folder/"scores.json").read_text())
    with np.load(folder/"predictions.npz") as z:
        truth=np.concatenate([z[f"{fold}_actual"] for fold in range(5)])
        labels=outcome["score_genes"]
        replay=[]
        for name in ("none","progress","template","geometry"):
            for fold in range(5):
                base=f"{fold}_{name}"
                p=z[base+"_start"]
                c=z[base+"_cut"]
                damp=np.exp(-np.exp(z[base+"_r"]))
                np.testing.assert_allclose(c,p[:,None,:]*damp[None],atol=1e-12,rtol=0)
                np.testing.assert_allclose(c*damp[None],p[:,None,:]*damp[None]**2,atol=1e-12,rtol=0)
            prediction=z["pooled_"+name]
            prob=prediction[:,:,len(labels):]
            np.testing.assert_allclose(prob.sum(-1),1,atol=1e-12,rtol=0)
            assert np.min(prob)>=0
            err=np.diff(prediction-truth,axis=1).squeeze(1)[:,len(labels):]
            derivative=np.sqrt(np.mean(err**2))
            replay.append(abs(derivative-outcome["scores"][name]["fate_branch"]))
    assert max(replay)<1e-12
    return dict(folds=len(outcome["folds"]),checks=len(replay),max_error=float(max(replay)))


if __name__=="__main__":
    print(json.dumps(dict(natural=natural(Path(sys.argv[1])),actions=actions(Path(sys.argv[2]))),
                     indent=2,allow_nan=False))
