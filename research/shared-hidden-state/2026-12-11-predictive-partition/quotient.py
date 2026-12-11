"""Compress training-kernel rows equal for every next-day observable, replay on held pools."""
from pathlib import Path
import numpy as np
import json
from itertools import combinations

root=Path("/root/autodl-tmp/lcw_action_conditioned_distribution_flow_20261211/runs/natural")
with np.load(root/"weights.npz") as f:
    k=f["shared24"][0]
with np.load(root/"predictions.npz") as f:
    p=f["observed"]; roles=f["split"]; groups=f["group"]; counts=f["counts"]
representatives=[]
labels=[]
for i in range(4):
    matches=[j for j,r in enumerate(representatives) if np.max(abs(k[i]-k[r]))<1e-9]
    if not matches: representatives.append(i)
    labels.append(matches[0] if matches else len(representatives)-1)
a=np.eye(len(representatives))[labels]
r=k[representatives]
coarse=r@a
src,mid,end=p[roles=="test"].transpose(1,0,2)
z=src@a
pred=z@coarse@r
n=counts[roles=="test",1].sum(1,keepdims=True)
gain=n/(n+16)
updated=((1-gain)*(z@coarse)+gain*mid@a)@r
original=src@k@k
orig_update=((1-gain)*(src@k)+gain*mid)@k
def pool_rmse(pred):
    e=(((pred-end)@np.triu(np.ones((4,4)))[:,:3])**2).mean(1)
    g=groups[roles=="test"]
    return np.sqrt(np.mean([e[g==v].mean() for v in np.unique(g)]))
out=Path("runs/quotient");out.mkdir(parents=True,exist_ok=True)
np.savez_compressed(out/"model_predictions.npz",A=a,R=r,K=coarse,z=z,pred=pred,updated=updated)
summary=dict(labels=labels,row_gap=float(abs(k-a@r).max()),open_replay=float(abs(pred-original).max()),
             update_replay=float(abs(updated-orig_update).max()),open_rmse=pool_rmse(pred),updated_rmse=pool_rmse(updated))
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
