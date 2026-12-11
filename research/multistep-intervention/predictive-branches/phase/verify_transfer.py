"""Recompute WOT timing and response metrics from held batch C2 after locking the clock."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wot",type=Path,required=True)
    parser.add_argument("--time",type=Path,required=True)
    parser.add_argument("--phase",type=Path,required=True)
    args=parser.parse_args()
    scores=json.loads((args.phase/"transfer.json").read_text())
    delta=[]
    with np.load(args.wot) as source:
        for name,row in scores.items():
            _,cond,first,second=name.split("_")
            kept=(source["condition"]==cond)&(source["batch"]=="C2")
            days=source["days"][kept]
            data=source["x"][kept]
            index={v:i for i,v in enumerate(days)}
            starts=sorted(t for t in days if t+float(first) in index and t+float(first)+float(second) in index)
            hours=np.array(starts)*24.
            truth=data[[index[t+float(first)+float(second)] for t in starts]]
            with np.load(args.phase/(name+"-transfer.npz")) as r, np.load(args.time/(name+".npz")) as original:
                np.testing.assert_array_equal(hours,r["hours"])
                np.testing.assert_array_equal(truth,r["truth"])
                for m in ("existing","locked"):
                    p=r[m+"_p"]
                    candidate=original["tangent_cache_joint_paths"]
                    prediction=np.einsum("nk,nkg->ng",p,candidate)
                    np.testing.assert_allclose(prediction,r[m+"_pred"],rtol=0,atol=1e-12)
                    q=np.array([[hours[np.searchsorted(v.cumsum(),s)] for s in (.1,.9)] for v in p])
                    metrics=dict(rmse=np.mean(np.linalg.norm(prediction-truth,axis=1)/np.sqrt(truth.shape[1])),
                                 hard_rmse=np.mean(np.linalg.norm(candidate[np.arange(len(p)),p.argmax(1)]-truth,axis=1)/np.sqrt(truth.shape[1])),
                                 brier=np.mean(np.sum((p-np.eye(len(p)))**2,axis=1)),
                                 time_mae=np.mean(abs((p*hours).sum(1)-hours)),
                                 width80=np.mean(q[:,1]-q[:,0]),coverage80=np.mean((q[:,0]<=hours)&(hours<=q[:,1])))
                    delta.extend(abs(value-row[m][key]) for key,value in metrics.items())
    assert len(delta)==72 and max(delta)<1e-10
    record=dict(metrics=len(delta),maximum_difference=max(delta))
    (args.phase/"transfer-verification.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record)


if __name__=="__main__":
    main()
