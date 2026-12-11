"""Compare endogenous composition feedback and matched age controls on real schedules."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit, logsumexp

from composition import CALIBRATION, TIMES, schedules

MENUS = ([8,9,10], [14,17], [15,18], [16,19])
METHODS = ("constant","age","feedback","frozen","swapped","snapshot","direct","observed_feedback",
           "observed_snapshot","observed_constant","observed_direct","random")


def composition(z):
    return expit(z[...,1]-z[...,0])


def fit(log_count,train):
    result={}
    timing=np.diff(TIMES)
    days=(TIMES[:-1]+TIMES[1:])/2
    for mode in ("constant","age","feedback"):
        rates=[]
        for action in range(8):
            start=log_count[:-1,action][:,train,:]
            end=log_count[1:,action][:,train,:]
            valid=np.isfinite(start+end).all(-1)
            rate=(end-start)/timing[:,None,None]
            if mode=="feedback":
                ctx=(composition(start)+composition(end))/2-.5
            elif mode=="age":
                ctx=np.broadcast_to(days[:,None]/28-.5, valid.shape)
            else:
                ctx=np.zeros(valid.shape)
            reg=np.stack([np.ones(valid.sum()),ctx[valid]],axis=1)
            w=np.broadcast_to(timing[:,None], valid.shape)[valid]
            w=w/w.sum()
            coef=np.linalg.solve(reg.T@(w[:,None]*reg)+np.diag([0.,.025]),reg.T@(w[:,None]*rate[valid]))
            rates.append(coef)
        result[mode]=np.stack(rates)
    return result


def step(z,a,b,par,mode,initial,override):
    if mode in ("feedback","swapped"):
        def vel(t,y):
            return par[0]+par[1]*(composition(y)-.5)
    elif mode in ("frozen","snapshot"):
        def vel(t,y):
            return par[0]+par[1]*(initial-.5)
    elif mode=="age":
        def vel(t,y):
            return par[0]+par[1]*(t/28-.5)
    else:
        def vel(t,y):
            return par[0]
    if override is not None:
        mass=logsumexp(z)
        z=mass+np.log([1-override,override])
    sol=solve_ivp(vel,(a,b),z,rtol=1e-8,atol=1e-9)
    if not sol.success:
        raise ValueError(sol.message)
    return sol.y[:,-1]


def direct_increments(log_count,train,held):
    observed=np.diff(log_count[:,:8],axis=0)
    left,right=train
    interp=(held-left)/(right-left)
    model=(1-interp)*observed[:,:,left]+interp*observed[:,:,right]
    if not np.isfinite(model).all():
        raise ValueError("Incomplete direct continuous control")
    return model


def path(conditions, plan, mix, origin, par, direct, mode, cutcopy=None, supplied=None):
    timeline=[origin]
    segment_composition=composition(origin)
    for j,(a,b) in enumerate(zip(TIMES[:-1],TIMES[1:])):
        current=timeline[-1]
        observation=supplied if j==4 else None
        swap=cutcopy if j==4 else None
        if observation is not None:current=observation
        if j%2==0:segment_composition=composition(current)
        action=plan[j//2]
        raw=mode.removeprefix("observed_")
        if raw=="direct": nxt=current+direct[j,action]
        else:
            fit_as="feedback" if raw in ("frozen","swapped","snapshot") else raw
            context=segment_composition if raw=="snapshot" else composition(origin)
            nxt=step(current,a,b,par[fit_as][action],raw,context,swap)
        timeline.append(nxt)
    return np.stack(timeline)


def available_menus(excluded):
    plans=schedules()
    for menu in MENUS:
        assert np.all(plans[menu,:2]==plans[menu[0],:2])
        if not set(menu)&excluded:yield menu


def tests(archive, metadata, out):
    out.mkdir(exist_ok=True,parents=True)
    scores, outputs, coefficients={}, {}, {}
    for line in CALIBRATION:
        counts=archive[line+".counts"]
        area=archive[line+".area"]
        log_count=np.log(counts)
        meta=metadata[line]
        excluded={j-1 for j in meta["excluded_one_based"]}
        assert not excluded & set(range(8))
        plans=schedules()
        source=np.nanmean(counts[0,:8],axis=0)
        records={}
        for held in range(3):
            train=[d for d in range(3) if d!=held]
            params=fit(log_count,train)
            direct=direct_increments(log_count,train,held)
            coefficients[line+f"_{held}_direct"]=direct
            for kind,w in params.items():coefficients[line+f"_{held}_{kind}"]=w
            for menu in available_menus(excluded):
                true=log_count[:,menu,held]
                truth=logsumexp(true,axis=-1)
                raw_area=np.log(area[:,menu,held])
                if not np.isfinite(truth[[0,4,-1]]).all() or not np.isfinite(raw_area[[0,4,-1]]).all():
                    continue
                measured=np.log(np.mean(counts[4,menu,held],axis=0))
                swap_seed=np.log(source[(held+1)%3])
                alt_path=path(menu[0],plans[menu[0]],held,swap_seed,params,direct,"feedback")
                observed_cut=composition(alt_path[4])
                outcomes={}
                for mode in METHODS:
                    if mode=="random":
                        predictions=np.zeros_like(true)
                    else:
                        same_input=dict(cutcopy=observed_cut if mode=="swapped" else None,
                                        supplied=measured if mode.startswith("observed_") else None)
                        predictions=np.stack([path(route,plans[route],held,np.log(source[held]),
                                                   params,direct,mode,**same_input) for route in menu], axis=1)
                        np.testing.assert_allclose(predictions[:5,:1].repeat(len(menu),axis=1),predictions[:5],atol=1e-9)
                    end=logsumexp(predictions[-1],axis=-1)
                    chooser=np.isclose(end,end.min(),atol=1e-10,rtol=0)
                    real_count=truth[-1]-truth[0]
                    real_area=raw_area[-1]-raw_area[0]
                    result={"count_regret":np.mean(real_count[chooser])-real_count.min(),
                            "area_regret":np.mean(real_area[chooser])-real_area.min()}
                    if mode!="random":
                        if mode.startswith("observed_"):
                            cut=logsumexp(measured)
                        elif mode=="swapped":
                            cut=logsumexp(predictions[4],axis=-1)
                        else:
                            cut=logsumexp(predictions[4],axis=-1)
                        change=end-cut
                        change_error=change-(truth[-1]-truth[4])
                        q=composition(predictions[-1])-composition(true[-1])
                        result.update(change_mse=np.mean(change_error**2),branch_mse=np.mean((change_error[:,None]-change_error)[np.triu_indices(len(menu),1)]**2),
                                      composition_mse=np.mean(q*q))
                    records.setdefault(mode,[]).append(result)
                    outcomes[mode]=predictions
                tag=f"{line}_{held}_{menu[0]}"
                outputs[tag+"_truth"]=true
                outputs[tag+"_area"]=raw_area
                for name,array in outcomes.items():outputs[tag+"_"+name]=array
        summary={}
        for m,rows in records.items():
            means={key:np.mean([r[key] for r in rows]) for key in rows[0]}
            summary[m]={key.removesuffix("_mse")+"_rmse" if key.endswith("_mse") else key:
                        np.sqrt(v) if key.endswith("_mse") else v for key,v in means.items()}
            summary[m]["menus"]=len(rows)
        scores[line]=summary
    np.savez_compressed(out/"weights.npz",**coefficients)
    np.savez_compressed(out/"predictions.npz",**outputs)
    (out/"summary.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ecology",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    with np.load(args.ecology/"predictions.npz",allow_pickle=False) as f:
        tests(f,json.loads((args.ecology/"unique-scores.json").read_text()),args.out)
