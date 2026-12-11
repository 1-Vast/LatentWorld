"""Scoring-rule sensitivity of the frozen NLL-trained predictors."""
import json
from pathlib import Path

import numpy as np


def run(file):
    a=np.load(file)
    y=a["y"]
    keys=["balanced fate cloud","balanced empirical pairs","uniform share","independent","RNA direct joint","common"]
    scores={k:(np.sum(a[k]**2-2*a[k]*y,axis=(1,2))+1) for k in keys}
    B=np.random.default_rng(725).integers(len(y),size=(10000,len(y)))
    diff={}
    for key in keys:
        d=scores["balanced fate cloud"]-scores[key]
        diff[key]=[float(d.mean()),*np.quantile(d[B].mean(1),[.025,.975]).tolist()]
    return {"n":len(y),"paired_Brier":{k:float(v.mean()) for k,v in scores.items()},"cloud_minus":diff}


if __name__=="__main__":
    files=list(Path(".").glob("*-pred.npz"))+list(Path("libraries").glob("*-pred.npz"))
    Path("sensitivity.json").write_text(json.dumps({p.stem:run(p) for p in files},indent=2))
