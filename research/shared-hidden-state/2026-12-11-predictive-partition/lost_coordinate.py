"""Does the actual held-out future benefit from the coordinate a frozen kernel discards?"""
from pathlib import Path
import json
import numpy as np
from natural_kernel import direct, balance, losses

root=Path("/root/autodl-tmp/lcw_action_conditioned_distribution_flow_20261211/runs/natural")
with np.load(root/"predictions.npz") as f:
    p,group,donor,role=[f[k] for k in ("observed","group","donor","split")]
tr,va,te=[role==k for k in ("train","val","test")]
wt,wv=balance(group[tr],donor[tr]),balance(group[va],donor[va])
summary,weights={},{}
for t,s in ((0,1),(1,2),(0,2)):
    x,y=p[:,t],p[:,s]
    short=np.column_stack([x[:,0],x[:,1],x[:,2:].sum(1)])
    # Identical four-column input layout. Only the final, within-class contrast differs.
    for name,last in (("merged",np.zeros(len(x))),("restored",x[:,2]-x[:,3])):
        inp=np.column_stack((short,last))
        best=None
        for kind in ("ridge","rbf"):
            for pen in (.001,.01,.1,1.,10.):
                pred,pars=direct(inp,y,tr,wt,kind,pen)
                risk=wv@losses(pred[va],y[va])
                if best is None or risk<best[0]:best=(risk,pred,kind,pen,pars)
        _,pred,kind,pen,pars=best
        key=f"{t+1}_{s+1}_{name}"
        pool={}
        for g in np.unique(group[te]):
            mask=te & (group==g)
            pool[str(g)]=float(np.sqrt(balance(group[mask],donor[mask])@losses(pred[mask],y[mask])))
        summary[key]=dict(kind=kind,penalty=pen,rmse=np.sqrt(np.mean(np.square(list(pool.values())))),pools=pool)
        weights[key+"_pred"]=pred
        for k,v in pars.items():weights[key+"_"+k]=v
out=Path("runs/lost_coordinate");out.mkdir(parents=True,exist_ok=True)
np.savez_compressed(out/"archive.npz",**weights)
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
