"""Validation-only selection of decay strength and matched direct RNA competitors."""
from pathlib import Path
import json

import numpy as np

from atlas_forecast import load, rms, stage_residual
from natural_kernel import balance

root=Path("/root/autodl-tmp/lcw_corpora_20261204")
out=Path("runs/atlas_decay");out.mkdir(exist_ok=True)
base=Path("runs/atlas_forecast")
m,src,tgt,enc,_,_=load(root/"large/temporal/edges.npz",Path("runs/static_atlas/geometry.npz"))
(xr,yr),_=stage_residual(m,src,tgt)
with np.load(base/"predictions.npz") as f:
    i,j,split,pool,donor,truth=[f[k] for k in ("first","second","split","pool","donor","truth")]
with np.load(base/"weights.npz") as f:
    weights={k:f[k] for k in f.files}
train,val,test=[split==s for s in ("train","val","test")]
study=m["background_id"][i]
source,h=xr[:,:len(enc)]/weights["scale"],m["elapsed_hours"]
targets={"Cuomo":test&(study=="Cuomo"),"Jerber":test&(study=="Jerber"),"all":test}
w=balance(pool[train],donor[train])


def measure(p,mask):
    return rms(truth[mask]-p[mask],pool[mask],donor[mask])


def summarize(p):
    return {label:measure(p,keep) for label,keep in targets.items()}


def ridge(features):
    # Kernel ridge from the identical state, or complete encoder input as upper reference.
    ref=features[train]
    distances=np.maximum((features**2).sum(1)[:,None]+(ref**2).sum(1)-2*features@ref.T,0)
    width=np.median(distances[train][distances[train]>1e-12])
    best=None
    for kind,k in (("ridge",features@ref.T/features.shape[1]),("rbf",np.exp(-distances/(2*width)))):
        for alpha in (.001,.01,.1,1,10,100):
            dual=np.linalg.solve(k[train]+np.diag(alpha/w),truth[train])
            pred=k@dual
            score=measure(pred,val)
            if best is None or score<best[0]:
                best=score,kind,alpha,pred,dual,width
    return best


summary,archive={},{}
for label in ("random","static","future","joint","gradual","full_input"):
    z=source if label=="full_input" else source@weights[label+"_basis"]
    item={}
    for info,x in (("open",z[i]),("observed",np.column_stack([z[i],z[j]]))):
        _,kind,alpha,pred,dual,width=ridge(x)
        item["direct_"+info]=dict(scores=summarize(pred),kind=kind,penalty=alpha)
        archive[label+"_direct_"+info]=pred
        archive[label+"_dual_"+info]=dual
        archive[label+"_width_"+info]=width
    if label!="full_input":
        rate=weights[label+"_rate_per_24h"]
        reader=weights[label+"_reader"]
        for observed in (False,True):
            candidates=[]
            for mult in (0,.1,.25,.5,1.,2.,4.):
                a=np.exp(-h[i,None]*rate*mult/24)
                b=np.exp(-h[j,None]*rate*mult/24)
                mid=z[i]*a
                if observed:mid=(mid+z[j])/2
                p=(mid*b)@reader
                candidates.append((measure(p,val),mult,p))
            _,mult,p=min(candidates,key=lambda x:x[0])
            key="flow_observed" if observed else "flow_open"
            item[key]=dict(scores=summarize(p),multiplier=mult)
            archive[label+"_"+key]=p
        item["median_retained_abs_after_984h"]=float(np.median(np.exp(-rate*41)))
    summary[label]=item
np.savez_compressed(out/"archive.npz",**archive)
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
