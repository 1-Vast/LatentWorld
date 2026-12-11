"""Change only the paired model clock while holding every inferred root fixed."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run import FIT, SEEDS, SOURCES, RootFlow, load_data, scale


@torch.no_grad()
def control(data, output):
    torch.set_num_threads(1)
    x,motif,group=load_data(data)
    train=np.isin(group,FIT)
    rx,mu,sd=scale(x,train)
    m,_,_=scale(motif,train)
    panel=np.arange(x.shape[1]) % 4 == 0
    r=rx[:,~panel]
    rng=np.random.default_rng(391)
    references=m[np.concatenate([rng.choice(np.flatnonzero(group==g),32,replace=False) for g in FIT])]
    models, cache, scores, times={},{},{},{}
    labels=("paired","train_constant","rna_marginal","known_stage")
    targets=[("D2_to_D4",0,1,"4-2"),("D4_to_D6_1",1,1,"6-1"),("D4_to_D6_2",1,1,"6-2"),
             ("D2_to_D6_1",0,2,"6-1"),("D2_to_D6_2",0,2,"6-2")]
    with np.load(output/"predictions.npz") as previous:
        for seed in SEEDS:
            model=RootFlow(r.shape[1],m.shape[1],x.shape[1])
            model.load_state_dict(torch.load(output/f"paired-{seed}.pt",weights_only=True))
            mean_train=model.infer(r[train],m[train],False)[1].mean().item()
            models[str(seed)]={"paired_training_mean_t":mean_train}
            for s,g in enumerate(SOURCES):
                ix=group==g
                root,t,*_=model.infer(r[ix],m[ix],False)
                inferred=[]
                for row in references:
                    a,b=(torch.nn.functional.softplus(model.clock(torch.cat(
                        (r[ix],row.expand(ix.sum(),-1)),dim=1)))+1).chunk(2,dim=1)
                    inferred.append(a/(a+b))
                ts=(t,torch.full_like(t,mean_train),torch.stack(inferred).mean(0),
                    torch.full_like(t,(.2,.6)[s]))
                for name,ti in zip(labels,ts):
                    state=model.advance(root,ti)
                    forecast=[]
                    for h in range(3):
                        pred=(model.rna(state).numpy().mean(0)*sd+mu)[panel]
                        forecast.append(pred)
                        if name=="paired":
                            np.testing.assert_allclose(pred,previous[f"paired-{seed}"][s,h],rtol=0,atol=1e-6)
                        state=model.advance(state,.4)
                    cache[name,seed,s]=forecast
                    times.setdefault(name,{}).setdefault(g,[]).append(float(ti.mean()))
            for task,s,h,target in targets:
                y=x[group==target][:,panel].astype(float).mean(0)
                for name in labels:
                    error=np.sqrt(np.mean((y-cache[name,seed,s][h])**2))
                    scores.setdefault(task,{}).setdefault(name,[]).append(float(error))
    summary={}
    for task,records in scores.items():
        summary[task]={n:{"mean_rmse":float(np.mean(v)),"seed_rmse":v,
                          "paired_better_seeds":int((np.asarray(records["paired"])<v).sum()),
                          "paired_worse_seeds":int((np.asarray(records["paired"])>v).sum())}
                       for n,v in records.items()}
    arrays={f"{n}-{k}-{s}":np.stack(v) for (n,k,s),v in cache.items()}
    np.savez_compressed(output/"time-control-predictions.npz",**arrays)
    (output/"time-control.json").write_text(json.dumps(dict(seeds=SEEDS,models=models,
        clocks=times,held_rmse=summary),indent=2)+"\n")
    for task,metrics in summary.items():
        print(task,{n:round(info["mean_rmse"],5) for n,info in metrics.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    a=p.parse_args()
    control(a.data,a.run)
