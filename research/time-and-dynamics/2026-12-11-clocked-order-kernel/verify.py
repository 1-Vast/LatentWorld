"""Recompute stored scores and exact continuous-time state continuations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


TAU=np.array([1.8,5.,15.,45.])
AGE=np.array([4.,12.,35.])
S=np.array([1,-1,-1,1])


def closed(q, start, clock, light, weight, last_only=False):
    """Independent expanded solution, including response and age at saved cut."""
    events=np.flatnonzero(light)
    events=events[events>start]
    B=weight[3:].reshape(3,3)
    tail=q[:len(TAU)]
    history=q[len(TAU):]
    out=[]
    for c in clock:
        response=tail*np.exp(-(c-start)/TAU)
        for i,t in enumerate(events[events<=c]):
            old=events[:i]
            carry=history*np.exp(-(t-start)/AGE)
            if len(old):
                trace=np.exp(-(t-old[:,None])/AGE)
                carry=trace[-1] if last_only else carry+trace.sum(0)
            mode=weight[:3]+B@carry
            response=response+np.diff(np.eye(len(TAU)),axis=1)@mode*np.exp(-(c-t)/TAU)
        out.append(response.sum())
    return np.array(out)


def checker(errors,a,b):
    d=float(np.max(np.abs(np.array(a)-np.array(b))))
    errors.append(d)
    assert d<1e-10


def order_check(path, primary, weights, errors):
    w=int(primary["equal_gap_multiset"][0])
    with np.load(path,allow_pickle=False) as f:
        y=f["view0_truth"].mean(0)-f["view1_truth"].mean(0)
        checker(errors,y,f["real"])
        d=[]
        for v in range(2):
            offset=int(f[f"view{v}_probe"])
            c=int(f[f"view{v}_cut"])
            axis=np.r_[offset-1,offset+np.arange(1,w)]
            z=closed(f[f"view{v}_past"],c,axis,f[f"view{v}_light"],weights["rank2"])
            d.append(z[1:]-z[0])
        checker(errors,d[0]-d[1],f["rank2"])
        for k,v in primary["probe_rmse"].items():
            checker(errors,np.sqrt(np.mean((f[k]-y)**2)),v)
        return len(primary["probe_rmse"])


def pair_check(path, primary, weights, errors):
    with np.load(path,allow_pickle=False) as f:
        y=f["role0_actual"].mean(0)-f["role1_actual"].mean(0)
        checker(errors,y,f["true"])
        s,t=f["slots"][:2]
        o=int(f["origin"])
        width=int(t-s)
        j=f["index"]
        for method in ("additive","rank1","rank2","full","last_gap"):
            vals=[closed(np.zeros(7),o,j,f[f"role{v}_history"],weights[method],last_only=method=="last_gap")
                  for v in range(2)]
            checker(errors,vals[0]-vals[1],f["pred_"+method])
        for n,r in primary["scores"].items():
            h=int(n)
            use=(j>=s+(0 if h==2 else (h//2)*width))&(j<s+h*width)
            for k,v in r["by_model"].items():
                branch=(f["pred_"+k]-y)**2
                checker(errors,np.sqrt(branch[use].mean()),v["branch_rmse"])
                checker(errors,np.sqrt(branch[use&(j>=s+(h-1)*width)].mean()),v["last_slot_rmse"])
        return sum(len(x["by_model"]) for x in primary["scores"].values())


def four_check(path, row, errors):
    with np.load(path,allow_pickle=False) as f:
        y=S@f["delta"].mean(0)
        checker(errors,y,f["real"])
        checker(errors,f["isolated_additive"],np.zeros_like(y))
        for k,v in row["factorial_rmse"].items():
            checker(errors,np.sqrt(np.mean((f[k]-y)**2)),v["branch_rmse"])
    return len(row["factorial_rmse"])


def validate(out):
    scores=json.loads((out/"scores.json").read_text())
    checked=defaultdict(int)
    e=[]
    with np.load(out/"weights.npz",allow_pickle=False) as w:
        for k,v in scores["paired"].items():
            checked["branch_reports"]+=pair_check(out/(k+"_paired.npz"),v,w,e)
        for k,v in scores["ordered_nine"].items():
            checked["probe_reports"]+=order_check(out/(k+"_ordered.npz"),v,w,e)
        for k,s in scores["factorial"].items():
            for tag,p in s.items():
                checked["factorial_reports"]+=four_check(out/f"{k}_{tag}.npz",p,e)
    for k,v in scores["external"].items():
        with np.load(out/f"external_{k}.npz",allow_pickle=False) as f:
            for model,rmse in v["factual_rmse"].items():
                checker(e,np.sqrt(f[model].mean(0)),rmse)
                checked["external_factual"]+=1
            for model, rmse in v["ordered_three"]["rmse"].items():
                checker(e,np.sqrt(np.mean((f["order_"+model]-f["pair"])**2)),rmse)
                checked["external_order"]+=1
    x=np.array([.38,-.29,.16,-.4])
    checker(e,x*np.exp(-.7/TAU)*np.exp(-1.8/TAU),x*np.exp(-2.5/TAU))
    return dict(checked,maximum_replay_error=max(e))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("directory",type=Path)
    a=arg.parse_args()
    print(json.dumps(validate(a.directory),indent=2))
