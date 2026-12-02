"""Run the released evaluator on the 44 held clones and original training contrasts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def rows(ids, targets, forecasts=None):
    records=[]
    for i,key in enumerate(ids):
        for arm,label in enumerate(("A","B")):
            name=str(key)
            v=targets[i,arm]
            record=dict(group=name,start_id=name,start_signature=name,trajectory=name+label,
                        target_id=name+label+"D6",prestep_id=name+label+"D4",durations=(48.,48.),
                        backgrounds=("larry","larry"),origin_clock=(48.,),context=("larry",),
                        schedule=(label,label),panel=np.isfinite(v),truth=v)
            if forecasts is not None:
                record["prediction"]=forecasts[i,arm]
            records.append(record)
    return records


def replay(args):
    sys.path.insert(0,str(args.core.resolve()))
    from src.world.trajectory_evaluation import _branch_scores
    with np.load(args.panel) as raw:
        ids,x,count=raw["clone"],raw["x"],raw["count"]
    mid=(count[:,1:3]>0).all(1)
    end=(count[:,3:5]>0).all(1)
    ok=(count[:,0]>0)&(mid|end)
    fold=np.full(len(ids),-1)
    strata=2*mid+end
    for value in np.unique(strata[ok]):
        ix=sorted(np.flatnonzero(ok&(strata==value)),key=lambda i:hashlib.sha256(
                  ("v4-outer/"+str(ids[i])).encode()).digest())
        fold[ix]=np.arange(len(ix))%5
    held,summary=[],[]
    for k in range(5):
        tr=(fold>=0)&(fold!=k)&end
        te=(fold==k)&end
        with np.load(args.run/f"fold{k}"/"held.npz") as pred:
            np.testing.assert_allclose(x[te,3:5],pred["rna6"])
            forecasts=pred["branch_open"]
            base=pred["geomed"]
        result=_branch_scores(rows(ids[te],x[te,3:5],forecasts),rows(ids[tr],x[tr,3:5]),
                              lambda own,other:other["prediction"])
        out=result["residual"]
        for i,record in enumerate(out["rows"]):
            y=x[te,3][i]-x[te,4][i]
            expected=float(np.sqrt(np.mean((y-base[i])**2)))
            np.testing.assert_allclose(record["train_geometric_median"],expected,atol=1e-8,rtol=0)
            assert record["geometric_median_training_groups"]==int(tr.sum())
            held.append({"id":record["group"],"geomed":record["train_geometric_median"],"open":record["open"]})
        summary.append(out["comparisons"]["train_geometric_median"])
    assert len(held)==len({r["id"] for r in held})==44
    return dict(units=len(held),mean={m:np.mean([r[m] for r in held]) for m in ("open","geomed")},
                folds=summary,units_detail=held)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("core","run","panel","out"): p.add_argument("--"+opt,type=Path,required=True)
    args=p.parse_args()
    result=replay(args)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result["mean"])
