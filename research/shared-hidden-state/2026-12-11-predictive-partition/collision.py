"""Worst-case indistinguishable starting distributions under a frozen 24 h kernel."""
from pathlib import Path
from itertools import product,combinations
import json
import numpy as np

root=Path("/root/autodl-tmp/lcw_action_conditioned_distribution_flow_20261211/runs/natural")
with np.load(root/"weights.npz") as f:
    k=f["shared24"][0]
with np.load(root/"predictions.npz",allow_pickle=False) as f:
    p=f["observed"]; role=f["split"]
cdf=np.triu(np.ones((4,4)))[:,:3]
rows=[]
for bits in product((0,1),repeat=3):
    label=np.array((0,*bits))
    if not label.any():continue
    pairs=[(i,j) for i,j in combinations(range(4),2) if label[i]==label[j]]
    read=np.eye(2)[label]
    row={"labels":label.tolist()}
    for steps in (1,2):
        future=np.linalg.matrix_power(k,steps)
        row[f"coarse_gap_{steps}"]=max(abs((future[i]-future[j])@read[:,1]) for i,j in pairs)
        row[f"readout_gap_{steps}"]=max(np.sqrt(np.mean(((future[i]-future[j])@cdf)**2)) for i,j in pairs)
    rows.append(row)
result={"partitions":rows,"best_closure":min(rows,key=lambda r:r["coarse_gap_1"]),
        "best_two_step_readout":min(rows,key=lambda r:r["readout_gap_2"])}
Path("runs/collision").mkdir(parents=True,exist_ok=True)
Path("runs/collision/summary.json").write_text(json.dumps(result,indent=2)+"\n")
