"""Quantify the size and orientation of state-specific effects without changing predictions."""
import json,sys
from pathlib import Path
import numpy as np
from collections import defaultdict
p=Path(sys.argv[1]);ar=np.load(p/"predictions.npz")
lines=json.loads((p/"splits.json").read_text())["lines"]
rs=json.loads((p/"scores_full.json").read_text())
values=defaultdict(list)
for r in rs:
    if r["panel"]!="primary" or r["group"]=="pooled":continue
    tag=f"primary_{r['fold']}_g{lines.index(r['line'])}_{r['group']}"
    y,b,q=[ar[tag+"_"+k] for k in ("utility","common","open")]
    i,j=np.triu_indices(len(y),1)
    obs=(y-b)[i]-(y-b)[j];pred=(q-b)[i]-(q-b)[j]
    values[r["line"]].append([np.mean(obs**2),np.mean(pred**2),np.mean(obs*pred)])
m=np.mean([np.mean(v,axis=0) for v in values.values()],axis=0)
result=dict(observed_residual_rms=m[0]**.5,predicted_correction_rms=m[1]**.5,
            ratio=(m[1]/m[0])**.5,weighted_uncentered_cosine=m[2]/np.sqrt(m[0]*m[1]))
(p/"residual.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
