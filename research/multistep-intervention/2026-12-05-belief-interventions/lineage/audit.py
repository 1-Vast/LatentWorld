"""Rescore archived conditional predictions using explicit cell-frequency sums."""
from pathlib import Path
from hashlib import sha256
import json

import numpy as np


report = json.loads(Path("results.json").read_text())
receipt = {}
for window in ("late","early"):
    filename = Path(window + "-forecasts.npz")
    ar = np.load(filename)
    roots = ar["parent"]
    differences = []
    row_error = 0.
    distinct = 0
    for side, lhs, rhs in (("forward","a","b"),("backward","b","a")):
        data = report[window]["result"][side]["all"]["models"]
        for name,summary in data.items():
            key = name+"/"+side
            if key not in ar: continue
            q = ar[key]; u = ar[lhs]; v = ar[rhs]
            assert (q > 0).all()
            row_error=max(row_error,float(abs(q.sum(2)-1).max()))
            per_root=[]
            for root in np.unique(roots):
                parents=[]
                for ix in np.flatnonzero(roots==root):
                    parents.append(-sum(float(u[ix,i]*v[ix,j]*np.log(q[ix,i,j]))
                                      for i in range(3) for j in range(3)))
                per_root.append(sum(parents)/len(parents))
            differences.append(abs(sum(per_root)/len(per_root)-summary["nll"]))
            distinct+=1
    assert max(differences)<1e-12 and row_error<1e-12
    receipt[window]=dict(matched_summaries=distinct, maximum_nll_difference=max(differences),
                         row_probability_error=row_error,prediction_sha256=sha256(filename.read_bytes()).hexdigest())
Path("verification.json").write_text(json.dumps(receipt,indent=2))
