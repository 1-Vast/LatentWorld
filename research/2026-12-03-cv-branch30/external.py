"""Transfer the locked IRIS choices to held WM989 clone descendants after refitting."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
import torch
from branch_transition import BranchTransition
from study_cv import SPECS, save, sha


def datafold(x,y0,y1,train):
    n = len(x)
    i = 2*np.arange(n)
    j = i+1
    # Columns have already been selected using training clones.
    center = x[train].mean(0)
    _,_,vt = np.linalg.svd(x[train]-center,full_matrices=False)
    z = (x-center) @ vt[:4].T
    z /= np.maximum(z[train].std(axis=0),.03)
    a = np.zeros((2*n,6))
    a[i,0] = 1
    y = np.zeros((2*n,64))
    y[i],y[j] = y0,y1
    base = np.empty_like(y)
    base[i],base[j] = y0[train].mean(0),y1[train].mean(0)
    return SimpleNamespace(train=train,action=a,base=base,d={"g":np.repeat(np.arange(n),2)},
                           z={"open":z},i=i[train],j=j[train],pw=np.ones(len(train)),
                           dy=y0[train]-y1[train])


def main(hist,out,lockfile):
    lock=json.loads(lockfile.read_text())["folds"]
    paths=[v["path"] for v in lock.values()]
    torch.set_num_threads(1)
    with (hist/"wm989_groups.tsv").open() as handle:
        rows=list(csv.DictReader(handle,delimiter="\t"))
    mat=sparse.load_npz(hist/"wm989_counts.npz").tocsr()
    sizes=np.asarray(mat.sum(1)).ravel()
    mat=(sparse.diags(1e4/sizes)@mat).tocsr()
    mat.data=np.log1p(mat.data)
    routes=json.loads((hist/"wm989_routes.json").read_text())
    lookup={}
    for k,row in enumerate(rows):
        if int(row["n"])>=2:
            lookup.setdefault(row["library"],{})[row["clone"]]=k
    out.mkdir(parents=True,exist_ok=True)
    arrays,report={},[]
    for first, arms in routes.items():
        for left,right in itertools.combinations(arms,2):
            sets=[lookup[s] for s in (first,left,right)]
            clones=sorted(set.intersection(*(set(t) for t in sets)),
                          key=lambda c:hashlib.sha256(c.encode()).digest())
            n=len(clones)
            if n<6:
                continue
            pa=len(report)
            x,y0,y1=[mat[[t[c] for c in clones]] for t in sets]
            scores={}
            for k,held in enumerate(np.array_split(np.arange(n),n//2)):
                tr=np.setdiff1d(np.arange(n),held)
                ab=np.asarray((y0[tr]+y1[tr]).mean(axis=0)).ravel()
                genes=np.argsort(-ab,kind="stable")[:64]
                f=datafold(*(u[:,genes].toarray() for u in (x,y0,y1)),tr)
                m=BranchTransition(f,out/"fits"/f"p{pa}_f{k}")
                z=f.z["open"].copy()
                z[held]=z[np.roll(held,1)]
                pred=dict(native=m.original(m.z,"open"),common=f.base,zero=f.base*0)
                for label,kw in (("transfer",{}),("swapped",dict(z=z,tag="swap")),
                                 ("no_state",dict(no_state=True)),("pca",dict(ordinary_pca=True))):
                    pred[label]=np.mean([m.predict(path,SPECS,**kw) for path in paths],axis=0)
                truth=(y0[held][:,genes]-y1[held][:,genes]).toarray()
                key=f"p{pa}_f{k}"
                arrays[key+"_truth"]=truth
                arrays[key+"_genes"]=genes
                arrays[key+"_clones"]=np.array([clones[i] for i in held])
                for label,p in pred.items():
                    q=p[2*held]-p[2*held+1]
                    arrays[key+"_"+label]=q
                    scores.setdefault(label,[]).extend(np.sqrt(np.mean((q-truth)**2,axis=1)).tolist())
            report.append(dict(path=[first,left,right],n=n,means={k:float(np.mean(v)) for k,v in scores.items()}))
    means={k:float(np.mean([r["means"][k] for r in report])) for k in report[0]["means"]}
    np.savez_compressed(out/"predictions.npz",**arrays)
    save(out/"scores.json",dict(lock_sha=sha(lockfile),paths=report,means=means))
    print(means)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for opt in ("hist","out","lock"):
        p.add_argument("--"+opt,type=Path,required=True)
    args=p.parse_args()
    main(args.hist,args.out,args.lock)
