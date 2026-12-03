"""Recompute every external path and candidate-group score from saved arrays."""
import hashlib
import json
from pathlib import Path
import numpy as np
from check import metric
from run100 import OUT, write

report=json.loads((OUT/"external_summary.json").read_text())
arrays=np.load(OUT/"external/wm989.npz")
gap=0.
checks=0
for i,path in enumerate(report["wm989"]["paths"]):
    for name,expected in path["means"].items():
        errors=[]
        for k in range(3):
            key=f"wm{i}_{k}_"
            d=arrays[key+name]-arrays[key+"truth"]
            errors.extend(np.linalg.norm(d,axis=1)/np.sqrt(d.shape[1]))
        assert len(errors)==path["n"]
        gap=max(gap,abs(np.mean(errors)-expected))
        checks+=1
raw=np.load(OUT/"external/lung.npz")
for i,group in enumerate(report["lung"]["groups"]):
    for name,scores in group["results"].items():
        values=metric("lung",raw[f"{i}_y"],raw[f"{i}_{name}"][:,None])
        gap=max(gap,max(abs(values[k]-v) for k,v in scores.items()))
        checks+=len(values)
for name,rec in json.loads((OUT/"exports.json").read_text()).items():
    assert hashlib.sha256((OUT/"deploy"/name).read_bytes()).hexdigest()==rec["sha256"]
assert gap < 1e-10
write("external_audit.json",dict(scores_recomputed=checks,max_error=float(gap),weight_files=5))
print(checks,gap)
