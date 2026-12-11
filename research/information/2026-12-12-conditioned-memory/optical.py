"""Leave-date-out test on real light/dark suffixes at common previous-pulse ages."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from conditional import basis
from memory import fit


def compare_windows(light):
    age=np.full(len(light),-1,dtype=int)
    last=-1
    for i,a in enumerate(light):
        if last>=0:
            age[i]=i-last
        if a:
            last=i
    feasible=[t for t in range(20,len(light)-9)
              if 3<=age[t]<=60 and not np.any(light[t+1:t+10])]
    events=[]
    for v in sorted(set(age[feasible])):
        bright=[t for t in feasible if age[t]==v and light[t]]
        dark=[t for t in feasible if age[t]==v and not light[t]]
        options=sorted((abs(b-d),b,d) for b in bright for d in dark if abs(b-d)>=30)
        seen_black,seen_white=set(),set()
        for _,b,d in options:
            if b not in seen_white and d not in seen_black:
                events.append((b,d,v))
                seen_white.add(b)
                seen_black.add(d)
    return events


def events(path):
    with np.load(path,allow_pickle=False) as d:
        pairs=compare_windows(d["light"])
        ys=d["y"].astype(float)
        track=d["track"]
        windows=[]
        for b,d,age in pairs:
            t=np.array([b,d])
            both=np.stack([ys[:,i-20:i+10] for i in t])
            keep=np.isfinite(both).all(axis=(0,2))
            if np.count_nonzero(keep)<12:
                continue
            for action,i in ((1,b),(0,d)):
                values=ys[keep]
                current=values[:,i-3:i].mean(1)
                change=current-values[:,i-6:i-3].mean(1)
                older=values[:,i-12:i-7].mean(1)
                trend=(older-values[:,i-20:i-15].mean(1))/8
                x=np.column_stack([current,change,np.full(len(current),np.log(age)),older,trend])
                y=values[:,[i+2,i+6,i+9]]
                windows.append(dict(x=x,y=y,arm=action,cue=i,track=track[keep],pair=(b,d),age=age))
        return windows


def design(row,offset,scale,name,action=None):
    x=(row["x"]-offset)/scale
    act=row["arm"] if action is None else action
    age=x[:,2]
    c=np.column_stack([basis(x[:,:2]),age,age**2,age*x[:,0]])
    out=np.column_stack([c,act*c])
    if name=="current":
        return out
    if name=="past_level":
        return np.column_stack([out,x[:,3],act*x[:,3]])
    if name=="history_common":
        return np.column_stack([out,x[:,3:]])
    if name=="history_action":
        return np.column_stack([out,x[:,3:],act*x[:,3:]])
    raise ValueError(name)


def run(source,out):
    out.mkdir(exist_ok=True,parents=True)
    fields={p.stem:events(p) for p in sorted(source.glob("min3_mean*.npz"))}
    assert len(fields)==6 and all(fields.values())
    scores=[]
    support={date:dict(pairs=len(data)//2,tracks_per_pair=[len(r["track"]) for r in data[::2]],
                       pair_indices=[r["pair"] for r in data[::2]],
                       ages=[int(r["age"]) for r in data[::2]])
             for date,data in fields.items()}
    for held,test in fields.items():
        other=[d for date,d in fields.items() if date!=held]
        x=np.concatenate([r["x"] for q in other for r in q])
        offset=x.mean(0)
        scale=np.maximum(x.std(0),1e-10)
        y=np.concatenate([r["y"] for q in other for r in q])
        w=np.concatenate([np.full(len(r["y"]),1/(len(other)*len(q)*len(r["y"])))
                          for q in other for r in q])
        archives={f"win{i}_truth":r["y"] for i,r in enumerate(test)}
        for name in ("current","past_level","history_common","history_action"):
            z=np.concatenate([design(r,offset,scale,name) for q in other for r in q])
            coef=fit(z,y,w)
            archives[name+"_weights"]=coef
            factual,centered,branch=[],[],[]
            for i in range(0,len(test),2):
                a,b=test[i:i+2]
                actual=a["y"]-b["y"]
                pred=[]
                for j,r in enumerate((a,b)):
                    hats=[design(r,offset,scale,name,act)@coef for act in (0,1)]
                    archives[f"win{i+j}_{name}"]=np.stack(hats)
                    err=hats[r["arm"]]-r["y"]
                    factual.append(np.mean(err**2,axis=0))
                    centered.append(np.mean((err-err.mean(0))**2,axis=0))
                    pred.append(hats[1]-hats[0])
                e=(.5*(pred[0]+pred[1])-actual).mean(0)
                branch.append(e**2)
            for k,items in zip(("factual","within","branch"),(factual,centered,branch)):
                for t,m in zip((2,6,9),np.mean(items,axis=0)):
                    scores.append(dict(date=held,minute=t,model=name,metric=k,mse=float(m),pairs=len(test)//2))
        np.savez_compressed(out/(held+".npz"),**archives)
    (out/"OPTICAL_SUPPORT.json").write_text(json.dumps(support,indent=2)+"\n",encoding="utf-8")
    with (out/"OPTICAL_RESULTS.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.source,a.output)
