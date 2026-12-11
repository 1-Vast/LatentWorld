"""Recover the locked outer-fold weights and verify deployment from source cells."""
import json
import sys
from pathlib import Path

import numpy as np
from run import Step, cdist, coordinates, weighted_centers


def export(src, root):
    d = dict(np.load(src,allow_pickle=False))
    saved = json.loads((root/"results/scores.json").read_text())
    preds = np.load(root/"results/predictions.npz")["open"]
    errors = []
    for f in np.unique(d["fold"]):
        tr,te = np.flatnonzero(d["fold"]!=f),np.flatnonzero(d["fold"]==f)
        k,penalty = saved["selection"][f]["open"]
        p,m = coordinates(d,tr,k)
        mask = np.isin(d["group"],tr)
        w = 1/d["count"][d["group"][mask],d["stage"][mask]]
        anchors = weighted_centers(d["values"][mask].astype(float),w,k)
        pack = {"anchors":anchors,"genes":d["gene"],"arms":d["arms"],"train_ids":d["ids"][tr]}
        for arm in range(2):
            for s,t in ((0,1+arm),(1+arm,3+arm)):
                fit = Step(p,m,tr,d["count"],s,t,penalty,False)
                pack.update({f"{s}_{t}_{n}":getattr(fit,n) for n in ("matrix","before","after","keep")})
        target = root/"results"/f"weights-{f}.npz"
        np.savez_compressed(target,**pack)
        with np.load(target) as b:
            for row in te:
                x = d["values"][(d["group"]==row)&(d["stage"]==0)].astype(float)
                label = cdist(x,b["anchors"],"sqeuclidean").argmin(1)
                p0 = np.bincount(label,minlength=k)[None,:]/len(x)
                m0 = np.zeros((1,k,x.shape[1]))
                np.add.at(m0[0],label,x/len(x))
                for arm in range(2):
                    q,v = p0,m0
                    for s,t in ((0,1+arm),(1+arm,3+arm)):
                        step = Step.__new__(Step)
                        for n in ("before","after","keep","matrix"):
                            setattr(step,n,b[f"{s}_{t}_{n}"])
                        q,v = step(q,v)
                    errors.append(np.max(np.abs(v.sum(1)[0]-preds[row,arm])))
    assert max(errors)<1e-11
    (root/"weights-check.json").write_text(json.dumps({"folds":5,"arm_predictions":len(errors),
             "max_delta":float(max(errors))},indent=2))


if __name__=="__main__":
    export(Path(sys.argv[1]),Path(sys.argv[2]))
