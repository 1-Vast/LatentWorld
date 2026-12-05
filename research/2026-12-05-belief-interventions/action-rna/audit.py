"""Independently rescore saved branch vectors in both assays."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd

ref=json.loads(Path("results.json").read_text())
archive=np.load("a375-pred.npz")
methods=ref["A375"]["scores"]
err=[]
identical=[]
for name,old in methods.items():
    diffs=[archive[f"{i}/{name}"]-archive[f"{i}/truth"] for i in [1,2]]
    actual=sum(np.linalg.norm(d)/np.sqrt(d.size) for d in diffs)/len(diffs)
    err.append(abs(old-actual))
    if all(np.array_equal(archive[f"{i}/{name}"],archive[f"{i}/common"]) for i in (1,2)):
        identical.append(name)
root=Path("/root/autodl-tmp/lcw_v5_report10_20261203/history")
meta=pd.read_csv(next(root.glob("*.csv.gz"))).sort_values("barcode_number")
prefix=list(map(tuple,meta[["step2_"+a for a in ("TgfB","BMP","Wnt","RA","Fgf","Shh")]].to_numpy()))
archive=np.load("iris-pred.npz")
for name,old in ref["IRIS"]["scores"].items():
    by={}
    for k in archive:
        if not k.endswith("/rows"):continue
        base=k[:-5];idx=archive[k];pred=archive[base+"/"+name];obs=archive[base+"/truth"]
        for i,j in combinations(range(len(idx)),2):
            if prefix[idx[i]]==prefix[idx[j]]:
                diff=(obs[i]-pred[i])-(obs[j]-pred[j])
                by.setdefault(prefix[idx[i]],[]).append(np.linalg.norm(diff)/np.sqrt(diff.size))
    err.append(abs(sum(sum(v)/len(v) for v in by.values())/len(by)-old))
assert max(err)<1e-12
Path("verification.json").write_text(json.dumps(dict(recomputed_metrics=len(err),
    maximum_rmse_difference=max(err),a375_identical_vectors_both_directions=identical),indent=2))
