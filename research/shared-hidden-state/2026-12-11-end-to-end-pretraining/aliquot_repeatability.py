"""Measure cell-sampling repeatability of true future residuals, separately from model fit."""
from pathlib import Path
import json

import numpy as np

from aliquot import panel
from atlas_forecast import load, stage_residual
from natural_kernel import balance

root=Path("/root/autodl-tmp")
edge=root/"lcw_corpora_20261204/large/temporal/edges.npz"
geometry=root/"lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz"
archive=Path("runs/aliquot/predictions.npz")
meta,x,y,a,b,_=load(edge,geometry)
_,(ref_x,ref_y)=stage_residual(meta,x,y)
(src,tgt),_=panel(edge,meta,np.r_[a,b])
with np.load(archive,allow_pickle=False) as p:
    i,j,split,pool,donor=[p[k] for k in ("first","second","split","pool","donor")]
    np.testing.assert_array_equal(tgt[j,:,len(a):]-ref_y[j,None,len(a):],p["actual"])
    original={k:p[k] for k in p.files if k.endswith("_open")}
t=meta["source_time_hours"]
elapsed=meta["elapsed_hours"]
held=split=="test"


def center(z,cohort,times,units):
    z=z.copy()
    for g in np.unique(cohort):
        for t in np.unique(times[cohort==g]):
            q=(cohort==g)&(times==t)
            w=balance(cohort[q],units[q])
            z[q]-=np.einsum("i,ijk->jk",w,z[q])
    return z


def math(z,w):
    norm=lambda y:float(w@np.mean(y*y,axis=1))
    fixed=float(w@np.mean(z[:,0]*z[:,1],axis=1))
    energy=(norm(z[:,0])+norm(z[:,1]))/2
    return dict(energy=energy,cross_half=fixed,same_pool_repeatability=fixed/energy)

result={}
for study in ("Cuomo","Jerber","all"):
    use=held if study=="all" else held&(meta["background_id"][i]==study)
    stage=t[j[use]]+elapsed[j[use]]
    w=balance(pool[use],donor[use])
    y=tgt[j[use],:,len(a):]
    change=y-src[j[use],:,len(a):]
    centered=center(y,pool[use],stage,donor[use])
    centered_change=center(change,pool[use],stage,donor[use])
    scores={}
    for family in ("static","future","reproducible","future_reproducible"):
        x=np.stack([original[f"{family}_{h}_open"][use]+ref_y[j[use],len(a):] for h in (0,1)],axis=1)
        x=center(x,pool[use],stage,donor[use])
        d=x-centered[:,::-1]
        scores[family]=float(np.sqrt(w@np.mean(d*d,axis=(1,2))))
    result[study]=dict(windows=int(use.sum()),future_centered=math(centered,w),change_centered=math(centered_change,w),
                       centered_open_rmse=scores)
(Path("runs/aliquot")/"repeatability.json").write_text(json.dumps(result,indent=2)+"\n")
