"""Recover complete cell-event predictions from frozen optical weights without fitting."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

import optical_duration as model


def run(panels, source, target):
    target.mkdir(exist_ok=True,parents=True)
    fits=json.loads((source/"optical_duration_fits.json").read_text())
    ref=json.loads((source/"optical_duration_scores.json").read_text())
    model.TAU_SLOW,model.TAU_FAST=ref["tau"]
    s,f=model.TAU_SLOW,model.TAU_FAST
    peak=np.log(s/f)/(1/f-1/s)
    model.PEAK_SCALE=np.exp(-peak/s)-np.exp(-peak/f)
    events,_=model.load_panels(panels)
    original={(e.study,e.day,e.well,e.second):e for e in events}
    total=0
    with np.load(source/"optical_duration_events.npz",allow_pickle=False) as bank:
        for fold,fit in fits.items():
            selected=np.flatnonzero(bank["fold"].astype(str)==fold)
            assert len(selected)==fit["test_events"]
            rows=[]
            for j in selected:
                k=(bank["study"][j],bank["day"][j],bank["well"][j],bank["second"][j])
                rows.append(replace(original[k],wrong=int(bank["wrong"][j])))
            batch=model.stack(rows)
            actual=batch["y"]
            open_pred,residual,state=[],[],[]
            for key in model.METHODS:
                w=fit["parameters"][key]
                p=model.predict(batch,key,w)
                open_pred.append(p)
                residual.append(p[:,1:]+(actual[:,:1]-p[:,:1])*np.asarray(w["residual_gain"]))
                if key.startswith("flow"):
                    state.append(model.observe_state(batch,w,p[:,0],actual[:,0]))
            arrays={"open":np.stack(open_pred,axis=1),"residual_update":np.stack(residual,axis=1),
                    "state_update":np.stack(state,axis=1)}
            split=np.r_[0,np.cumsum([len(e.x) for e in rows])]
            for j,idx in enumerate(selected):
                part=slice(split[j],split[j+1])
                e=arrays["open"][part]-actual[part,None,:]
                np.testing.assert_allclose(np.mean(e**2,axis=0),bank["open_mse"][idx],atol=1e-12,rtol=0)
            total+=len(actual)
            np.savez_compressed(target/f"fold_{fold}.npz",truth=actual,source_event=selected,row_offsets=split,
                                offsets_within_selected_event=np.concatenate([np.arange(len(e.x)) for e in rows]),
                                method=model.METHODS,state_method=model.FLOW_METHODS,**arrays)
    (target/"receipt.json").write_text(json.dumps(dict(replayed_folds=len(fits),cell_events=total,
            note="Rows retain order of complete tracks in each source event; original panel audit identifies the field."),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("panels","source","out"):
        p.add_argument("--"+f,required=True,type=Path)
    a=p.parse_args()
    run(a.panels,a.source,a.out)
