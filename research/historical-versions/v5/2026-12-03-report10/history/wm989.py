"""Evaluate observed RNA of sibling clone descendants within a timed path."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import sparse


def score_pair(x,y0,y1,clones,archive,prefix):
    order=sorted(range(len(clones)),key=lambda i: hashlib.sha256(clones[i].encode()).digest())
    pairs=list(itertools.combinations(order,2)) if len(order)<=16 else list(zip(order,order[1:]+order[:1]))
    losses={label:{c:[] for c in clones} for label in ("mean","own","swapped")}
    checks=0
    for fold,(i,j) in enumerate(pairs):
        tr=np.array([m for m in order if m!=i and m!=j])
        # Rankings depend only on the response of training clones.
        abundance=np.asarray((y0[tr]+y1[tr]).mean(axis=0)).ravel()
        g=np.argsort(-abundance,kind="stable")[:64]
        origin=x[:,g].toarray()
        delta=(y0[:,g]-y1[:,g]).toarray()
        center=origin[tr].mean(axis=0)
        d=origin[tr]-center
        target=delta[tr].mean(axis=0)
        scale=d.std(axis=0)
        scale[scale<1e-8]=1.
        d=d/scale
        coef=np.linalg.solve(d.T@d+0.5*len(tr)*np.eye(64),d.T@(delta[tr]-target))
        ys=delta[[i,j]]
        own=target+(origin[[i,j]]-center)/scale@coef
        key=prefix+f"_f{fold}"
        archive[key]=np.stack([ys,np.broadcast_to(target,ys.shape),own])
        for lab,pred in (("mean",target),("own",own),("swapped",own[::-1])):
            errors=np.sqrt(np.mean((pred-ys)**2,axis=1))
            for idx,e in zip((i,j),errors):
                losses[lab][clones[idx]].append(e)
        checks+=2
    return {label:float(np.mean([np.mean(v) for v in group.values()])) for label,group in losses.items()},checks


def main():
    ar=argparse.ArgumentParser()
    ar.add_argument("out",type=Path)
    ar.add_argument("matrix",type=Path)
    ar.add_argument("groups",type=Path)
    ar.add_argument("routes",type=Path)
    args=ar.parse_args()
    routes=json.loads(args.routes.read_text())
    with args.groups.open() as f: rows=list(csv.DictReader(f,delimiter="\t"))
    counts=sparse.load_npz(args.matrix).tocsr()
    assert len(rows)==counts.shape[0]
    sizes=np.asarray(counts.sum(axis=1)).ravel()
    assert np.min(sizes)>0
    counts=(sparse.diags(10000/sizes)@counts).tocsr()
    counts.data=np.log1p(counts.data)
    archive={}
    report={}
    for threshold in (1,2,3):
        table={}
        for i,r in enumerate(rows):
            if int(r["n"])>=threshold:
                table.setdefault(r["library"],{})[r["clone"]]=i
        paths=[]
        for first,variants in routes.items():
            for a,b in itertools.combinations(variants,2):
                sets=[table.get(k,{}) for k in (first,a,b)]
                clones=sorted(set.intersection(*(set(s) for s in sets)))
                row=dict(first=first,end_A=a,end_B=b,common_clones=len(clones))
                if len(clones)>=6:
                    data=[counts[[s[c] for c in clones]] for s in sets]
                    key=f"n{threshold}_{len(paths)}"
                    row["rmse"],row["test_predictions"]=score_pair(*data,clones,archive,key)
                paths.append(row)
        report[threshold]=paths
    (args.out/"wm989.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    if archive:
        np.savez_compressed(args.out/"wm989_predictions.npz",**archive)
    print([(r['common_clones'],r.get('rmse')) for r in report[2]])


if __name__=="__main__":
    main()
