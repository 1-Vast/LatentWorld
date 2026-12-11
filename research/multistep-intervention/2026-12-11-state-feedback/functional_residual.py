"""Separate age-associated drift from age-matched composition effects."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import logsumexp

from functional_feedback import available_menus, composition, direct_increments, fit, path
from composition import CALIBRATION, TIMES, schedules


def train(log_count, train_mix, age):
    rate=[]
    clock=np.diff(TIMES)
    for action in range(8):
        start=log_count[:-1,action][:,train_mix]
        end=log_count[1:,action][:,train_mix]
        pair=(composition(start)+composition(end))/2
        velocity=(end-start)/clock[:,None,None]
        # At the same age and action, each observation has equal weight.
        expected=np.nanmean(pair,axis=1)
        position=pair-expected[:,None]
        centered=velocity-np.nanmean(velocity,axis=1,keepdims=True)
        eligible=np.isfinite(position)&np.isfinite(centered).all(-1)
        coeff=np.sum(position[eligible,None]*centered[eligible],axis=0)/(np.sum(position[eligible]**2)+.05)
        rate.append((expected,coeff))
    return rate


def predict(z,truth_cut,plan,age,feedback,mode):
    path=[z]
    for j,(s,t) in enumerate(zip(TIMES[:-1],TIMES[1:])):
        current=path[-1]
        if truth_cut is not None and j==4:current=truth_cut
        action=plan[j//2]
        r,b=age[action]
        q,coef=feedback[action]
        if mode=="age":
            corr=np.zeros_like(coef)
        elif mode=="snapshot":
            if j%2==0:
                shift=composition(current)-q[j]
            corr=shift*coef
        def vel(u,v):
            if mode=="feedback":
                dose=coef*(composition(v)-q[j])
            else:
                dose=corr
            return r+b*(u/28-.5)+dose
        sol=solve_ivp(vel,(s,t),current,rtol=1e-8,atol=1e-9)
        assert sol.success
        path.append(sol.y[:,-1])
    return np.asarray(path)


def work(root,out):
    exclusions=json.loads((root/"unique-scores.json").read_text())
    plans=schedules()
    record={}
    prediction_archive={}
    weights={}
    with np.load(root/"predictions.npz",allow_pickle=False) as f:
        for name in CALIBRATION:
            counts=f[name+".counts"]
            area=f[name+".area"]
            log_count=np.log(counts)
            seed=np.nanmean(counts[0,:8],axis=0)
            exclude={j-1 for j in exclusions[name]["excluded_one_based"]}
            all_menus=list(available_menus(exclude))
            metrics={}
            for hold in range(3):
                members=[j for j in range(3) if j!=hold]
                ordinary=fit(log_count,members)
                age=ordinary["age"]
                feedback=train(log_count,members,age)
                weights[f"{name}_{hold}_age"]=age
                weights[f"{name}_{hold}_q"]=np.stack([a for a,b in feedback])
                weights[f"{name}_{hold}_beta"]=np.stack([b for a,b in feedback])
                direct=direct_increments(log_count,members,hold)
                for menu in all_menus:
                    truth=logsumexp(log_count[:,menu,hold],axis=-1)
                    g=truth[-1]-truth[0]
                    ga=np.log(area[-1,menu,hold]/area[0,menu,hold])
                    if not np.isfinite(truth[[0,4,-1]]).all() or not np.isfinite(ga).all():
                        continue
                    for observed in (0,1):
                        measured=np.log(counts[4,menu,hold].mean(0)) if observed else None
                        for mode in ("age","feedback","snapshot","direct"):
                            if mode=="direct":
                                pred=[path(r,plans[r],hold,np.log(seed[hold]),ordinary,direct,"direct",supplied=measured) for r in menu]
                            else:
                                pred=[predict(np.log(seed[hold]),measured,plans[r],age,feedback,mode) for r in menu]
                            pred=np.stack(pred,axis=1)
                            prediction_archive[f"{name}_{hold}_{menu[0]}_{observed}_{mode}"]=pred
                            total=logsumexp(pred,axis=-1)
                            # All candidate routes use a shared state until the selected action.
                            np.testing.assert_allclose(total[:5],np.repeat(total[:5,:1],len(menu),axis=1),atol=1e-8)
                            cut=total[4] if measured is None else logsumexp(measured)
                            errors=total[-1]-cut-(truth[-1]-truth[4])
                            chosen=np.isclose(total[-1],total[-1].min(),atol=1e-10,rtol=0)
                            branch=(errors[:,None]-errors)[np.triu_indices(len(menu),1)]
                            vals=[np.mean(errors**2),np.mean(branch**2),
                                  np.mean(g[chosen])-g.min(),np.mean(ga[chosen])-ga.min()]
                            metrics.setdefault(f"{mode}_{observed}",[]).append(vals)
            record[name]={m:dict(zip(("change","branch","regret_count","regret_area"),np.mean(v,axis=0)))
                          for m,v in metrics.items()}
            for val in record[name].values():
                val["change"]=np.sqrt(val["change"])
                val["branch"]=np.sqrt(val["branch"])
    out.mkdir(exist_ok=True,parents=True)
    (out/"summary.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(out/"predictions.npz",**prediction_archive)
    np.savez_compressed(out/"weights.npz",**weights)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ecology",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    work(a.ecology,a.out)
