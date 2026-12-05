"""Isolate auxiliary training from an extra measured modality at deployment."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run import FIT, SEEDS, SOURCES, RootFlow, fit, forecast, load_data, permutations, scale


def compare(data,out):
    torch.set_num_threads(1)
    x,motif,g=load_data(data)
    train=np.isin(g,FIT)
    rna,mean,sd=scale(x,train)
    m,_,_=scale(motif,train)
    panel=np.arange(x.shape[1])%4==0
    r=rna[:,~panel]
    swapped=m[permutations(g,3581)]
    with np.load(out/'predictions.npz') as original:
        arrays={k:original[k] for k in original if k.startswith("rna-")}
    for seed in SEEDS:
        for label,mt in (("aux_train",m),("shuffled_aux_train",swapped)):
            torch.manual_seed(seed)
            model=RootFlow(r.shape[1],m.shape[1],x.shape[1])
            fit(model,label,r,rna,mt,g,seed)
            torch.save(model.state_dict(),out/f"{label}-{seed}.pt")
            pred,_=forecast(model,r,torch.zeros_like(m),g,panel,mean,sd)
            arrays[f"{label}-{seed}"]=pred
    np.savez_compressed(out/'auxiliary-predictions.npz',**arrays)
    records={}
    comparisons=((0,1,"4-2"),(1,1,"6-1"),(1,1,"6-2"),(0,2,"6-1"),(0,2,"6-2"))
    for i,step,target in comparisons:
        y=x[g==target][:,panel].astype(float).mean(0)
        by={}
        for name in ("rna","aux_train","shuffled_aux_train"):
            values=[float(np.sqrt(np.mean((arrays[f"{name}-{s}"][i,step]-y)**2))) for s in SEEDS]
            by[name]=dict(seed_rmse=values,mean_rmse=float(np.mean(values)))
        records[SOURCES[i]+">"+target]=by
    (out/'auxiliary.json').write_text(json.dumps(records,indent=2)+"\n")
    for path,by in records.items():
        print(path,{n:round(v['mean_rmse'],5) for n,v in by.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    a=p.parse_args()
    compare(a.data,a.run)
