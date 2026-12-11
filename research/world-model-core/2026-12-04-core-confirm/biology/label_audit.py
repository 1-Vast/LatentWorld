"""Substitute every held-out pair label before fitting; verify identical predictions."""
import json
import os
from pathlib import Path

import numpy as np

import forecast as fc

original=fc.load


def substituted(name):
    x,y,split,g,classes=original(name)
    test=np.where(split=="test")[0]
    y[test]=y[test[::-1]]
    return x,y,split,g,classes


if __name__=="__main__":
    Path("target-permutation").mkdir(exist_ok=True)
    os.chdir("target-permutation")
    fc.load=substituted
    audit={}
    for name in ("M-csf","G-csf","CellTag"):
        fc.evaluate(name)
        old=np.load("../"+name+"-pred.npz")
        new=np.load(name+"-pred.npz")
        keys=[k for k in new if k not in ("group","classes","y")]
        changes=int(np.any(new["y"]!=old["y"],axis=(1,2)).sum())
        delta=max(float(abs(old[k]-new[k]).max()) for k in keys)
        assert changes>0 and delta==0
        audit[name]={"predicted_arrays":len(keys),"test_labels_changed":changes,"max_prediction_diff":delta}
    Path("../target-permutation.json").write_text(json.dumps(audit,indent=2))
