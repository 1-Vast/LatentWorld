"""Frozen diagnostic: time evidence, continuous phase and state collapse."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from model import World,fit
from study import macro


def main(args):
    sys.path.insert(0,str(args.core.resolve()))
    from src.world.physical_time import StageClock
    with np.load(args.panel) as a:
        tr=a["Cuomo_split"]=="train"
        xtrain,gt=a["Cuomo_x"][tr].astype(float),a["Cuomo_group"][tr]
    with np.load(args.run/"test.npz") as a:
        x,m,y,groups,actual=(a[k] for k in ("source","middle","truth","groups","actual"))
        saved=a["open"]
    own=World.load(args.run/"weights.npz")
    genes=own.a["genes"]
    clock=StageClock.fit(xtrain,[0.,24.,48.,72.],feature_names=genes.tolist(),condition_id="Cuomo")
    grids,phase = {},{}
    proof={}
    for source_model,loaded in (("open",own),("direct",World.load(args.run/"direct-weights.npz"))):
        for enabled in (False,True):
            w=fit(xtrain,gt,genes,replace(loaded.c,phase=enabled),clock)
            p,st=w.initial_state(x,genes)
            for n,route in ((1,"open"),(2,"direct")):
                ends=st
                for _ in range(2//n):ends=tuple(w.step(s,24*n) for s in ends)
                key=f"{source_model}_settings_{route}_phase_{int(enabled)}"
                for weight,q in (("uniform",np.full_like(p,.5)),("RNA",p),("date",np.eye(2)[actual])):
                    pred=w.readout(ends,q)
                    grids[key+"_"+weight]=macro(pred,y,groups)
                    proof[key+"_"+weight]=pred
            if enabled:
                initial=np.stack([s[0][:,-1]/w.a["phase_unit"] for s in st],axis=1)
                initial=initial[np.arange(len(x)),actual]
                phase[source_model]=dict(conditional_on_real_origin_median=float(np.median(initial)),
                    conditional_on_real_origin_range=np.quantile(initial,[0.,.25,.75,1.]).tolist(),
                    median_absolute_hours=float(np.median(abs(initial))))
    p,st=own.initial_state(x,genes)
    st1=tuple(own.step(s,24) for s in st)
    decoded=own.readout(st1,p)
    qhat=own.probabilities(decoded,np.array([1,2]))
    qreal=own.probabilities(m,np.array([1,2]))
    reencoded=tuple(own.encode(decoded,s+1) for s in range(2))
    measured=tuple(own.encode(m,s+1) for s in range(2))
    flow={}
    for name,states in (("branch",st1),("collapsed",reencoded),("measured",measured)):
        end=tuple(own.step(s,24) for s in states)
        for label,q in (("origin_probability",p),("predicted_probability",qhat),("measured_probability",qreal)):
            pred=own.readout(end,q)
            flow[name+"_"+label]=macro(pred,y,groups)
            proof[name+"_"+label]=pred
    np.testing.assert_allclose(proof["branch_origin_probability"],saved,atol=1e-12)
    def calibration(q):
        actual_p=q[np.arange(len(q)),actual]
        return dict(accuracy=float((q.argmax(1)==actual).mean()), log_loss=float(-np.log(np.maximum(actual_p,1e-300)).mean()),
                    brier=float(np.mean((q[:,1]-actual)**2)),hours_mae=float(np.mean(abs(q[:,1]-actual))*24))
    result=dict(phase_grid=grids,latent_phase_hours=phase,middle_flow=flow,
                clock={k:calibration(v) for k,v in (("source",p),("predicted_middle",qhat),("observed_middle",qreal))})
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"time-flow.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(args.out/"time-flow.npz",truth=y,groups=groups,actual=actual,p=p,qhat=qhat,qreal=qreal,**proof)
    print({k:v[0] for k,v in flow.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("core","panel","run","out"):ap.add_argument("--"+k,type=Path,required=True)
    main(ap.parse_args())
