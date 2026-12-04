"""Run from the release checkout, with its root on PYTHONPATH."""
import json
import sys
from pathlib import Path

import numpy as np
from src.world import CloneFateReference


def check(native, data, biddy):
    folds = []
    for path in sorted(native.glob("*/pred.npz")):
        key = path.parent.name
        root = data if key=="CellTag" else biddy/(key.split("-")[1].lower()+"-testing")
        with np.load(root/(key+".npz")) as ds:
            if "rep" in ds:
                a,b=ds["rep"].transpose(1,0,2)
                keep=(a.sum(1)>0)&(b.sum(1)>0)
                observed=(a[keep]/a[keep].sum(1,keepdims=True)+b[keep]/b[keep].sum(1,keepdims=True))/2
            else:
                keep=ds["future_n"]>=2
                observed=ds["y"][keep]
            training=ds["split"][keep]!="test"
            ref=CloneFateReference.fit(observed[training])
            with np.load(path) as pred:
                np.testing.assert_array_equal(ds["group"][keep][~training],pred["ids"])
                states=[ref.condition(p) for p in pred["p"]]
                pmax=float(np.max(abs(np.array([m.marginal() for m in states])-pred["p"])))
                qmax=float(np.max(abs(np.array([m.pair() for m in states])-pred["native cloud"])))
                assert max(pmax,qmax)<2e-7
                folds.append({"fold":key,"n":len(states),"max_marginal_error":pmax,"max_joint_error":qmax})
    assert len(folds)==11 and sum(r["n"] for r in folds)==303
    return {"folds":folds,"rows":sum(r["n"] for r in folds),
            "max_marginal_error":max(r["max_marginal_error"] for r in folds),
            "max_joint_error":max(r["max_joint_error"] for r in folds)}


if __name__=="__main__":
    result=check(*map(Path,sys.argv[1:4]))
    Path(sys.argv[4]).write_text(json.dumps(result,indent=2))
