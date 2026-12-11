"""Hold an actual sampling duration out of each fitted action-conditioned growth model."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from composition import CALIBRATION, TIMES, schedules
from functional_feedback import available_menus, composition, step


MODES=("constant","age","feedback")


def fitted(counts,train,length):
    clocks=np.flatnonzero(np.diff(TIMES)==length)
    days=TIMES[clocks]
    models={kind:[] for kind in MODES}
    for a in range(8):
        x,y=counts[clocks,a][:,train],counts[clocks+1,a][:,train]
        good=np.isfinite(x+y).all(-1)
        velocity=((y-x)/length)[good]
        q=((composition(x)+composition(y))/2-.5)[good]
        clock=np.broadcast_to(((days+length/2)/28-.5)[:,None],good.shape)[good]
        for kind,ctx in (("constant",np.zeros_like(q)),("age",clock),("feedback",q)):
            mat=np.stack([np.ones_like(ctx),ctx],axis=1)
            n=len(mat)
            coef=np.linalg.solve(mat.T@mat/n+np.diag([0,.025]),mat.T@velocity/n)
            models[kind].append(coef)
    return {kind:np.stack(values) for kind,values in models.items()}


def direct_rate(counts,train,held,length):
    t=np.flatnonzero(np.diff(TIMES)==length)
    x=counts[t,:8];y=counts[t+1,:8]
    own=(y-x)/length
    a,b=train
    frac=(held-a)/(b-a)
    rates=(1-frac)*own[:,:,a]+frac*own[:,:,b]
    assert np.isfinite(rates).all()
    return rates


def one(mode,x,a,stage,lo,hi,params,rates):
    actual=hi-lo
    if mode=="direct":return x+actual*rates[stage,a]
    if mode=="delta_zero":return x
    return step(x,lo,hi,params[mode][a],mode,composition(x),None)


def dynamic_error(y,p,start):
    return np.array([(logsumexp(y)-logsumexp(p))**2,np.mean((y-p)**2),
                     (composition(y)-composition(p))**2,
                     (logsumexp(y)-logsumexp(start))**2])


def score(rows):
    r=np.asarray(rows,dtype=float)
    return dict(zip(("total_rmse","subgroup_rmse","fraction_rmse","truth_change_rms"),
                    np.sqrt(r.mean(0))))|{"n":len(r)}


def analyze(root,out):
    out.mkdir(exist_ok=True,parents=True)
    plans=schedules()
    meta=json.loads((root/"unique-scores.json").read_text())
    report={}; complete={}; params_out={}
    with np.load(root/"predictions.npz",allow_pickle=False) as archive:
        for nm in CALIBRATION:
            counts=archive[nm+".counts"]
            y=np.log(counts)
            area=np.log(archive[nm+".area"])
            blocked={i-1 for i in meta[nm]["excluded_one_based"]}
            menus=list(available_menus(blocked))
            summary={}
            for fit_days in (3,4):
                short_clocks=np.flatnonzero(np.diff(TIMES)!=fit_days)
                scores={}; actions={}
                for held in range(3):
                    train=[i for i in range(3) if i!=held]
                    params=fitted(y,train,fit_days)
                    rates=direct_rate(y,train,held,fit_days)
                    for mode,coef in params.items():
                        params_out[f"{nm}_{fit_days}_{held}_{mode}"]=coef
                    params_out[f"{nm}_{fit_days}_{held}_direct"]=rates
                    for route in range(8,26):
                        if route in blocked: continue
                        for track,starts,ends in (("other_short",short_clocks,short_clocks+1),
                                                  ("week",range(0,8,2),range(2,9,2))):
                            for l,r in zip(starts,ends):
                                a=plans[route,l//2]
                                x,truth=y[l,route,held],y[r,route,held]
                                if not np.isfinite(x+truth).all():continue
                                for mode in (*MODES,"direct","delta_zero"):
                                    if track=="week":
                                        for elapsed,duration in (("actual",7.),("training_token",2.*fit_days)):
                                            p=one(mode,x,a,l//2,TIMES[l],TIMES[l]+duration,params,rates)
                                            scores.setdefault((track,mode,elapsed),[]).append(dynamic_error(truth,p,x))
                                            complete[f"{nm}_{fit_days}_{held}_{route}_{l}_{r}_{mode}_{elapsed}"]=p
                                        p0=one(mode,x,a,l//2,TIMES[l],TIMES[l]+4,params,rates)
                                        p1=one(mode,p0,a,l//2,TIMES[l]+4,TIMES[r],params,rates)
                                        p2=one(mode,x,a,l//2,TIMES[l],TIMES[r],params,rates)
                                        np.testing.assert_allclose(p1,p2,atol=2e-7,rtol=0)
                                    else:
                                        for elapsed,duration in (("actual",TIMES[r]-TIMES[l]),("training_token",fit_days)):
                                            p=one(mode,x,a,l//2,TIMES[l],TIMES[l]+duration,params,rates)
                                            scores.setdefault((track,mode,elapsed),[]).append(dynamic_error(truth,p,x))
                                            complete[f"{nm}_{fit_days}_{held}_{route}_{l}_{r}_{mode}_{elapsed}"]=p
                    for men in menus:
                        truth=y[:,men,held]
                        anc=np.log(np.mean(counts[4,men,held],axis=0))
                        for horizon,last in ((7,6),(14,8)):
                            if not np.isfinite(truth[[0,4,last]]).all() or not np.isfinite(area[[0,last]][:,men,held]).all():
                                continue
                            actual=logsumexp(truth[last],axis=-1)-logsumexp(truth[4],axis=-1)
                            ach=area[last,men,held]-area[0,men,held]
                            for mode in (*MODES,"direct","delta_zero"):
                                for elapsed,tstep in (("actual",7.),("training_token",2.*fit_days)):
                                    predicted=[]
                                    for r in men:
                                        state=anc
                                        for j in range(2,2+horizon//7):
                                            a=plans[r,j]
                                            state=one(mode,state,a,j,7*j,7*j+tstep,params,rates)
                                        predicted.append(state)
                                    predicted=np.stack(predicted)
                                    p=logsumexp(predicted,axis=-1)-logsumexp(anc)
                                    take=np.isclose(p,p.min(),atol=1e-9,rtol=0)
                                    residual=p-actual
                                    diff=(residual[:,None]-residual)[np.triu_indices(len(men),1)]
                                    val=[np.mean(residual**2),np.mean(diff**2),
                                         float(actual[take].mean()-actual.min()),float(ach[take].mean()-ach.min())]
                                    actions.setdefault((horizon,mode,elapsed),[]).append(val)
                                    complete[f"{nm}_{fit_days}_{held}_menu{men[0]}_{horizon}_{mode}_{elapsed}"]=predicted
                edges={"/".join(k):score(v) for k,v in scores.items()}
                decision={}
                for (h,m,t),rows in actions.items():
                    change,branch,cn,ar=np.mean(rows,axis=0)
                    decision[f"{h}/{m}/{t}"]=dict(change_rmse=np.sqrt(change),branch_rmse=np.sqrt(branch),
                                                 log_count_regret=cn,area_regret=ar,menus=len(rows))
                summary[fit_days]=dict(edges=edges,decisions=decision)
            report[nm]=summary
    np.savez_compressed(out/"predictions.npz",**complete)
    np.savez_compressed(out/"weights.npz",**params_out)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ecology",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    analyze(a.ecology,a.out)
