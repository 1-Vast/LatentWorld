"""Compare public PhysicalTimeTransition predictions to already frozen, held-out trajectories."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ARCHIVE = OUT.parent
RESEARCH = ARCHIVE.parents[2]
ROOT = RESEARCH.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RESEARCH/"time-and-duration/2026-12-02-time-model"))
from clock_head import learn, prepare
from src.world.physical_time import PhysicalTimeTransition
from src.world.progress import ProgressHead


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(key):
    if key=="cuomo":
        path=RESEARCH/"2026-12-01-server-rollout/inputs/cuomo.npz"
        with np.load(path) as d:
            complete=np.all(np.isfinite(d["mean"]),axis=(1,2)) & (d["cells"].min(1)>=10)
            e=d["experiment"]
            train=complete & (d["split"]=="train")
            dev=sorted(np.unique(e[train]),key=lambda s:hashlib.sha256(s.encode()).digest())[:3]
            fit=train & ~np.isin(e,dev)
            test=complete & (d["split"]=="test")
            assert not set(e[fit]).intersection(e[test])
            hours=np.arange(4.)*24
            return (d["mean"][fit],hours,d["mean"][test],hours,e[test],d["gene"],path)
    condition=key.split("_")[0]
    path=RESEARCH/"time-and-duration/2026-12-02-time-model/wot.npz"
    with np.load(path) as d:
        def ordered(batch):
            ix=np.flatnonzero((d["condition"]==condition) & (d["batch"]==batch))
            return ix[np.argsort(d["days"][ix])]
        c1,c2=ordered("C1"),ordered("C2")
        assert not set(d["gsm"][c1]).intersection(d["gsm"][c2])
        np.testing.assert_array_equal(d["days"][c1],d["days"][c2])
        if key.endswith("_gaps"):
            c1=c1[np.unique(np.r_[np.arange(0,len(c1),2),len(c1)-1])]
        return d["x"][None,c1],24*d["days"][c1],d["x"][None,c2],24*d["days"][c2],np.array(["C2"]),d["gene"],path


def fit_clock(train,t,genes,save):
    x=train.reshape(-1,len(genes))
    targets=np.tile(.05+.9*(t-t[0])/(t[-1]-t[0]),len(train))
    fitted=learn(prepare(x,genes),x,targets,3)
    keys=("gene","center","scale","basis","pcscale","wm","wc","multiplier")
    weights={k:fitted.w[k] for k in keys}
    weights["level"]=np.array("population")
    if save:
        np.savez_compressed(save,**weights)
        head=ProgressHead.load(save,level="population")
    else:
        head=ProgressHead(weights,"population")
    return head,fitted


def score(pred, target, pairs, groups):
    error=np.sqrt(np.mean((pred-target)**2,axis=-1))
    hops=pairs[:,1]-pairs[:,0]
    by_hop={str(h):float(np.mean([error[np.ix_(groups==g,hops==h)].mean() for g in np.unique(groups)]))
            for h in np.unique(hops)}
    return {"group_horizon_macro":float(np.mean(list(by_hop.values()))), "horizon":by_hop}


def run(key):
    train,train_hours,truth,hours,groups,genes,path=source(key)
    condition=key.split("_")[0]
    model=PhysicalTimeTransition.fit(train,train_hours,feature_names=genes,condition_id=condition)
    clock,old_clock=fit_clock(train,train_hours,genes,OUT/"cuomo_beta.npz" if key=="cuomo" else None)
    source_scope={"input":sha(path),"heldout_histories":len(truth),"heldout_groups":len(np.unique(groups)),
                  "training_histories":len(train),"training_dates_hours":train_hours.tolist(),
                  "residual_half_life_hours":model.half_life,"rank":model.loadings.shape[-1]}
    old_path=ARCHIVE/(key+".npz")
    result={}
    peaks={"sentinel":0.,"physical_mean_hours":0.,"beta_fitted_to_public_conversion":0.,"zero":0.}
    with np.load(old_path) as p:
        pairs=p["pairs"]
        np.testing.assert_array_equal(p["groups"],groups)
        np.testing.assert_array_equal(p["train_hours"],train_hours)
        endpoint=truth[:,pairs[:,1]]
        np.testing.assert_array_equal(p["truth"],endpoint)
        for method,arm in (("known","known"),("nearest","nearest"),("curve","all"),("beta","beta")):
            preds=np.empty_like(endpoint)
            phases={}
            for i in np.unique(pairs[:,0]):
                horizon=pairs[pairs[:,0]==i,1].max()
                dt=np.diff(hours[i:horizon+1])
                def query(raw_histories):
                    start=model.initial_state(raw_histories[:,i],feature_names=genes,condition_id=condition,
                                              start_hours=hours[i] if method=="known" else None,
                                              missing_phase="nearest" if method=="nearest" else "curve",
                                              progress_head=clock if method=="beta" else None)
                    traj,time=model.rollout(start,dt)
                    return start,traj,time
                state,pred,when=query(truth)
                sentinel=truth.copy()
                sentinel[:,i+1:]=8.76e4
                _,bad,bad_time=query(sentinel)
                peaks["sentinel"]=max(peaks["sentinel"],float(abs(pred-bad).max()),float(abs(when-bad_time).max()))
                origin=np.sum(state.hours*state.probability,axis=1)
                phases[i]=origin
                peaks["zero"]=max(peaks["zero"],float(abs(model.readout(state)-truth[:,i]).max()))
                peaks["physical_mean_hours"]=max(peaks["physical_mean_hours"],float(abs(when-origin[:,None]-np.cumsum(dt)).max()))
                if method=="beta":
                    mu=old_clock(truth[:,i])[0]
                    ref=train_hours[0]+np.clip((mu-.05)/.9,0,1)*(train_hours[-1]-train_hours[0])
                    peaks["beta_fitted_to_public_conversion"]=max(peaks["beta_fitted_to_public_conversion"],float(abs(origin-ref).max()))
                at=np.flatnonzero(pairs[:,0]==i)
                preds[:,at]=pred[:,pairs[at,1]-i-1]
            starts=np.unique(pairs[:,0])
            phase=np.stack([phases[i] for i in starts],axis=1)
            phase_delta=abs(phase-p[arm+"_phase"][:,starts]).max()
            pred_delta=abs(preds-p[arm]).max()
            assert phase_delta<1e-7, (key,arm,phase_delta)
            if key!="cuomo":
                assert pred_delta<1e-10,(key,arm,pred_delta)
            scores=score(preds,endpoint,pairs,groups)
            error=abs(phase-hours[starts])/24
            result[method]={**scores,"phase_mae_days":float(np.mean([error[groups==g].mean() for g in np.unique(groups)])),
                            "forecast_vs_frozen_max":float(pred_delta),"phase_vs_frozen_hours_max":float(phase_delta)}
    assert max(peaks.values()) < 1e-8, peaks
    return dict(**source_scope,frozen_sha=sha(old_path),n_paths=len(pairs),methods=result,checks=peaks)


if __name__=="__main__":
    keys=["Dox","Dox_gaps","2i","2i_gaps","serum","serum_gaps","cuomo"]
    results={k:run(k) for k in keys}
    files=[ROOT/"src/world/physical_time.py",ROOT/"src/world/progress.py",
           RESEARCH/"time-and-duration/2026-12-02-time-model/clock_head.py",OUT/"check.py",OUT/"cuomo_beta.npz"]
    receipt={"source_sha256":{str(p.relative_to(ROOT).as_posix()):sha(p) for p in files},"results":results}
    (OUT/"results.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print({k:round(v["methods"]["curve"]["group_horizon_macro"],6) for k,v in results.items()})
