"""Fix each held clock and replace only the inferred root with a training mean."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run import FIT, SEEDS, SOURCES, RootFlow, load_data, scale


@torch.no_grad()
def check(data,out):
    torch.set_num_threads(1)
    x,motif,g=load_data(data)
    train=np.isin(g,FIT)
    rna,mean,sd=scale(x,train)
    m,_,_=scale(motif,train)
    panel=np.arange(x.shape[1])%4==0
    r=rna[:,~panel]
    arrays={}
    report={}
    for seed in SEEDS:
        model=RootFlow(r.shape[1],m.shape[1],x.shape[1])
        model.load_state_dict(torch.load(out/f"paired-{seed}.pt",weights_only=True))
        common_root=model.infer(r[train],m[train],False)[0].mean(0,keepdim=True)
        for i,source in enumerate(SOURCES):
            row=g==source
            t=model.infer(r[row],m[row],False)[1]
            z=model.advance(common_root.expand(row.sum(),-1),t)
            path=[]
            for _ in range(3):
                path.append((model.rna(z).numpy().mean(0)*sd+mean)[panel])
                z=model.advance(z,.4)
            arrays[f"{seed}-{i}"]=np.stack(path)
    with np.load(out/"predictions.npz") as orig:
        for i,h,target in ((0,1,"4-2"),(1,1,"6-1"),(1,1,"6-2"),(0,2,"6-1"),(0,2,"6-2")):
            y=x[g==target][:,panel].astype(float).mean(0)
            observed=[float(np.sqrt(np.mean((orig[f"paired-{s}"][i,h]-y)**2))) for s in SEEDS]
            common=[float(np.sqrt(np.mean((arrays[f"{s}-{i}"][h]-y)**2))) for s in SEEDS]
            report[SOURCES[i]+">"+target]=dict(inferred=observed,training_root=common,
                mean_inferred=float(np.mean(observed)),mean_training_root=float(np.mean(common)))
    np.savez_compressed(out/"root-control-predictions.npz",**arrays)
    (out/"root-control.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:round(v["mean_training_root"],5) for k,v in report.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--run",required=True,type=Path)
    a=p.parse_args()
    check(a.data,a.run)
