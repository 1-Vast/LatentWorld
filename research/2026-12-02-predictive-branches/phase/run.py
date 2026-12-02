"""Select a starting-phase estimator on development cultures with the physical-step network frozen."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from clock import DEFAULT, PROPOSALS, fit_clock


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


@torch.no_grad()
def trajectories(net, x, groups, hours):
    dates=np.r_[0.,np.cumsum(hours.astype(np.float64))]
    result=[]
    for length in (1,2):
        for start in range(len(dates)-length):
            steps=hours[start:start+length]
            stages=np.array([k for k in range(len(dates)-length)
                             if np.array_equal(hours[k:k+length],steps)])
            src=torch.from_numpy(x[:,start].copy())
            candidates=[]
            for k in stages:
                z=net.start(src,int(k))
                for dt in steps:
                    z=net.step(z,torch.full((len(x),),float(dt),dtype=src.dtype))
                candidates.append(net.output(z,int(k+length)).numpy().astype(float))
            result.append(dict(start=start, length=length, stages=stages, hours=dates[stages],
                               origin=src.numpy(), labels=x[:,start+length], groups=groups,
                               forecasts=np.stack(candidates,axis=1), true_hour=dates[start]))
    return result


def measurements(q,p):
    prediction=np.einsum("nc,ncg->ng",p,q["forecasts"])
    ix=int(np.flatnonzero(q["stages"]==q["start"])[0])
    hot=np.eye(len(q["stages"]))[ix]
    cdf=p.cumsum(1)
    lo=q["hours"][np.argmax(cdf>=.1,axis=1)]
    hi=q["hours"][np.argmax(cdf>=.9,axis=1)]
    true=q["true_hour"]
    return prediction,dict(rmse=np.sqrt(np.mean((prediction-q["labels"])**2,axis=1)),
                           brier=((p-hot)**2).sum(1),mae_hours=abs(p@q["hours"]-true),
                           coverage80=((lo<=true)&(true<=hi)).astype(float),width80_hours=hi-lo)


def evaluate(clock,queries,cols,archive=None):
    samples={}
    for i,q in enumerate(queries):
        p=clock.posterior(q["origin"][:,cols],q["stages"])
        n,k=p.shape
        one=np.eye(k)
        known=int(np.flatnonzero(q["stages"]==q["start"])[0])
        if archive is not None:
            for key in ("forecasts","groups","labels","stages","hours","start","length","true_hour"):
                archive[f"{i}_{key}"]=q[key]
            archive[f"{i}_p"]=p
        for name,prob in (("soft",p),("hard",one[p.argmax(1)]),("uniform",np.ones_like(p)/k),
                          ("known",np.broadcast_to(one[known],p.shape))):
            _,metrics=measurements(q,prob)
            keys=["all",f"step{q['length']}"]
            if k>1: keys.extend(["ambiguous",f"ambiguous_step{q['length']}"])
            for key in keys:
                block=samples.setdefault(key,{}).setdefault(name,{})
                for m,v in metrics.items():
                    block.setdefault(m,[]).append(np.array([v[q["groups"]==g].mean()
                                                     for g in np.unique(q["groups"])]))
    return {k:{a:{m:float(np.mean(values)) for m,values in row.items()} for a,row in table.items()}
            for k,table in samples.items()}


def criterion(result):
    t=result["ambiguous"]
    return .5*sum(t["soft"][k]/t["uniform"][k] for k in ("rmse","brier"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    arch=args.archive/"project/research/2026-12-02-core-integration/architecture"
    sys.path.insert(0,str(arch))
    from compare import Predictor,Arm
    source=args.archive/"development-panels.npz"
    data=np.load(source)
    def get(name):
        x,g,role,h=[data[f"{name}_{k}"] for k in ("x","group","split","hours")]
        tr=x[role=="train"]
        net=Predictor(Arm("native"),torch.from_numpy(tr))
        net.load_state_dict(torch.load(arch/f"{name}-native-19.pt",map_location="cpu",weights_only=True))
        return x,g,role,h,tr,net.eval()
    x,g,role,h,train,net=get("Cuomo")
    val=role=="dev"
    queries=trajectories(net,x[val],g[val],h)
    incumbent=dict(DEFAULT)
    best=None
    best_round=None
    ledger=[]
    for i,(label,patch) in enumerate([("existing",DEFAULT),*PROPOSALS]):
        candidate={**incumbent,**patch}
        clock=fit_clock(train,g[role=="train"],candidate)
        cache={}
        values=evaluate(clock,queries,slice(None),cache)
        objective=criterion(values)
        accept=best is None or best-objective>=.0001
        ledger.append(dict(round=i,label=label,parent=best_round,accepted=accept,config=candidate,
                           objective=objective,development=values["ambiguous"]["soft"]))
        np.savez_compressed(out/f"dev-{i:02d}.npz",**cache)
        if accept:
            incumbent,best,best_round=candidate,objective,i
    write(out/"development.json",dict(selected=best_round,rounds=ledger,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    summary={}
    for name in ("Cuomo","Jerber"):
        x,g,role,h,train,net=get(name)
        trgroup=g[role=="train"]
        test=role=="test"
        held=trajectories(net,x[test],g[test],h)
        tags=sorted(set(trgroup),key=lambda u:hashlib.sha256(("clock-label/"+u).encode()).digest())
        sparse=np.isin(trgroup,tags[:max(1,round(.2*len(tags)))])
        for mode,rows,cols in (("full",np.ones(len(train),bool),slice(None)),
                               ("sparse",sparse,slice(None)),("clock16",np.ones(len(train),bool),slice(None,None,4))):
            for which,cfg in (("existing",DEFAULT),("selected",incumbent)):
                clock=fit_clock(train[rows][:,:,cols],trgroup[rows],cfg)
                tag=f"{name}-{mode}-{which}"
                cache={}
                values=evaluate(clock,held,cols,cache)
                np.savez_compressed(out/(tag+".npz"),**cache)
                np.savez_compressed(out/(tag+"-reference.npz"),x=train[rows][:,:,cols],groups=trgroup[rows])
                summary[tag]=dict(scores=values,calibration=clock.calibration,temperature=clock.temp,
                                  train_groups=int(len(np.unique(trgroup[rows]))),test_groups=int(len(np.unique(g[test]))))
    write(out/"scores.json",summary)
    print("selected",best_round,"objective",best,flush=True)


if __name__=="__main__":
    main()
