"""Descriptive direction-of-change check on actual subtypes with a 2-point shift."""
from pathlib import Path
import json
import numpy as np


meta=json.loads(Path("metadata.json").read_text())
report={}
for tag in ("Dasa","Moto"):
    pack=np.load(f"{tag}_fine-predictions.npz")
    p=pack["counts"]/pack["counts"].sum(-1,keepdims=True)
    ctrl=p[0,0]
    x,y=np.indices(p.shape[:2])
    keep=(x>0)&(y>0)
    for key in [(-1,-1),(2,4),(3,2)]:
        keep[key]=False
    obs=p[keep]-ctrl
    predicted=[pack[k][keep]-ctrl for k in ("b0_additive","b1_response_interaction","b1_gaussian")]
    report[tag]={}
    for k,label in enumerate(meta[tag]["fine"]):
        changed=abs(obs[:,k])>=.02
        if changed.any():
            report[tag][label]={"changed":int(changed.sum()),"increase":int((obs[:,k][changed]>0).sum()),
              "right":[int(((a[changed,k]*obs[changed,k])>1e-14).sum()) for a in predicted],
              "mean_abs_error":[float(np.mean(abs(a[:,k]-obs[:,k]))) for a in predicted]}
        edge_max=max(p[:,0,k].max(),p[0,:,k].max())
        if label in report[tag]:
            report[tag][label]["boundary_max"]=float(edge_max)
            report[tag][label]["held_max"]=float(p[keep,k].max())
            report[tag][label]["held_over_boundary_by_two_points"]=int((p[keep,k]>edge_max+.02).sum())
Path("directions.json").write_text(json.dumps(report,indent=2))
