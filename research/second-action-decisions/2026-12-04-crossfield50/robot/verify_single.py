"""Recompute the new clone outcomes from D6 cells, check disjointness and independent training."""
import json
import sys
from pathlib import Path

import numpy as np
from filter import LARRY


def main(root):
    d=np.load(LARRY); cells=d["values"].astype(float)
    dev=set(np.flatnonzero((d["count"]>0).all(1)))
    err=[]; n=0; tests=set(); values={}
    for f in (root/"single").glob("*.npz"):
        a,b=np.load(f),np.load(root/"single-replay"/f.name)
        for k in a.files:
            assert np.array_equal(a[k],b[k]);n+=1
    assert (root/"single/result.json").read_bytes()==(root/"single-replay/result.json").read_bytes()
    scores=json.loads((root/"single/result.json").read_text())
    for arm in (1,2):
        a=np.load(root/"single"/f"arm{arm}-predictions.npz");rows=a["rows"]
        assert not dev.intersection(rows) and not tests.intersection(rows)
        tests.update(rows)
        assert (d["count"][rows,arm]>0).all() and (d["count"][rows,3-arm]==0).all()
        true=[]
        for i in rows:
            mask=d["group"]==i
            true.append(cells[mask&(d["stage"]==3)].mean(0)-cells[mask&(d["stage"]==4)].mean(0))
        for key in scores[str(arm)]["scores"]:
            if key=="swapped":
                q=[np.linalg.norm(a["swap"][a["swap_source"]==j]-v) /
                   np.sqrt((a["swap_source"]==j).sum()*len(v)) for j,v in enumerate(true)]
            else:
                q=np.linalg.norm(np.array(true)-a[key],axis=1)/np.sqrt(cells.shape[1])
            values.setdefault(key,[]).extend(q);err.append(abs(np.mean(q)-scores[str(arm)]["scores"][key]))
    for key,val in values.items():err.append(abs(np.mean(val)-scores["all"]["scores"][key]))
    (root/"single-verification.json").write_text(json.dumps(dict(
        training_clones=len(dev),extra_distinct_clones=len(tests),
        overlap=len(dev.intersection(tests)),identical_arrays=n,independent_scores=len(err),
        max_score_delta=max(err)),indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
