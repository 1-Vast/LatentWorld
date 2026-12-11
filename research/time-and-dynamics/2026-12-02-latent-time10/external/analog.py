"""Direct empirical increments on matched physical horizons as a strong comparator."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


INPUT = "45fee8343a78d97d1d2b21c128d993bf5fcd7e01cb2db01e0b24657e26903e56"
# (nearest k eligible measured anchors; amount of their mean displacement added)
GRID = ((1,0.),(1,.5),(1,1.),(2,.5),(2,1.),(3,.5),(3,1.),(5,.5),(5,1.),(1000,1.))


def raw(a,c,b):
    mask=(a["condition"]==c)&(a["batch"]==b)
    t=a["days"][mask]; order=np.argsort(t)
    return t[order],a["x"][mask][order]


def predict(t,x,source,h,k,gain):
    use=np.flatnonzero(t+h<=t[-1]+1e-12)
    if not len(use):
        raise ValueError("No training analogs for this horizon")
    sd=x.std(0).clip(.08)
    d=(((x[use]-source)/sd)**2).mean(1)
    chosen=use[np.argsort(d,kind="stable")[:k]]
    dest=t[chosen]+h
    ix=np.searchsorted(t,dest).clip(1,len(t)-1)
    alpha=(dest-t[ix-1])/(t[ix]-t[ix-1])
    future=(1-alpha[:,None])*x[ix-1]+alpha[:,None]*x[ix]
    return source+gain*(future-x[chosen]).mean(0)


def main(args):
    assert sha256(args.panel.read_bytes()).hexdigest()==INPUT
    run=args.run
    baseline=json.loads((run/"frozen.json").read_text())
    output={}; fit_choice={}; pred_out={}
    with np.load(args.panel) as a:
        for c,lock in baseline.items():
            t,x=raw(a,c,"C1"); n=lock["nfit"]
            trials=[]
            for early in lock["development"]:
                before=len(early["fit_days"])
                np.testing.assert_array_equal(early["fit_days"],t[:before])
                ij=[(i,j) for i in range(n) for j in range(i+1,min(n,i+4)) if j>=before]
                trial=[]
                for k,gain in GRID:
                    losses=[]
                    for i,j in ij:
                        p=predict(t[:before],x[:before],x[i],t[j]-t[i],k,gain)
                        losses.append(float(np.sqrt(np.mean((p-x[j])**2))))
                    trial.append(float(np.mean(losses)))
                trials.append(trial)
            sel=int(np.argmin(np.mean(trials,0)))
            fit_choice[c]={"selected":sel,"candidates":GRID,"development":trials}
        (run/"analog-frozen.json").write_text(json.dumps(fit_choice,indent=2))
        with np.load(run/"predictions.npz") as archive:
            for c,lock in baseline.items():
                t,x=raw(a,c,"C1");qt,q=raw(a,c,"C2")
                k,gain=GRID[fit_choice[c]["selected"]]
                for mode in ("future","full_reference"):
                    m=lock["nfit"] if mode=="future" else len(t)
                    tag=c+"_"+mode
                    meta=archive[tag+"_meta"]
                    y=archive[tag+"_truth"]; world=archive[tag+"_world"]; direct=archive[tag+"_direct"]
                    preds=[]
                    independent=[]
                    for (i,j,*_) in meta:
                        i,j=int(i),int(j)
                        h=qt[j]-qt[i]
                        p=predict(t[:m],x[:m],q[i],h,k,gain)
                        candidates=[v for v in range(m) if t[v]+h<=t[m-1]+1e-12]
                        dist=lambda v: np.linalg.norm((x[v]-q[i])/x[:m].std(0).clip(.08))
                        ranked=sorted(candidates,key=dist)[:k]
                        summands=[np.array([np.interp(t[v]+h,t[:m],gene) for gene in x[:m].T])-x[v] for v in ranked]
                        second=q[i]+gain*sum(summands)/len(ranked)
                        independent.append(float(np.max(np.abs(second-p))))
                        preds.append(p)
                    preds=np.stack(preds)
                    err=lambda v:np.sqrt(np.square(v-y).mean(1))
                    masks={"all":np.full(len(y),True),"multi":meta[:,1]-meta[:,0]>=2,"quarter":meta[:,5].astype(bool)}
                    output[tag]={"selected":[k,gain],"max_prediction_replay_delta":max(independent),"slices":{
                        key:{"n":int(mask.sum()),"analog":float(err(preds)[mask].mean()),"world":float(err(world)[mask].mean()),
                             "direct":float(err(direct)[mask].mean()),"world_lower_than_analog_queries":int(np.sum(err(world)[mask]<err(preds)[mask]))}
                        for key,mask in masks.items() if mask.any()}}
                    assert max(independent)<1e-10
                    pred_out[tag]=preds
    np.savez_compressed(run/"analog.npz",**pred_out)
    (run/"analog.json").write_text(json.dumps(output,indent=2))
    print(json.dumps({k:r["slices"]["all"] for k,r in output.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    main(p.parse_args())
