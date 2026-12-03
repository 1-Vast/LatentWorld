"""Post-lock diagnostic: does the first-step update add predictive value to the 64-gene direct ridge?"""
import argparse
import json
from pathlib import Path
import numpy as np
from increment import predict, posterior

def load(path):
    with np.load(path) as a:return {k:a[k] for k in a.files}

def errors(pred, q):
    e=np.sqrt(np.mean((pred-q["y"])**2,axis=1))
    return float(np.mean([np.mean(e[q["groups"]==g]) for g in np.unique(q["groups"])]))

def front(folder, q):
    native=load(folder/"native.npz")
    model=load(folder/"open_model.npz")
    ref=native["reference"];x=q["x0"]
    p=posterior(native,x)
    ridge=np.einsum("ns,nsg->ng",p,ref[2:]+(x[:,None]-ref[:-2])@native["ridge_map"])
    paths=predict(model,x)
    return ridge,paths["open"]-paths["sham"]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path);ap.add_argument("out",type=Path);args=ap.parse_args()
    records={}
    for lock in sorted(args.root.glob("*/*/freeze.json")):
        folder=lock.parent;dev=load(folder/"dev.npz")
        base,extra=front(folder,dev)
        grid=(0.,.25,.5,.75,1.)
        trial=[errors(base+a*extra,dev) for a in grid]
        alpha=grid[int(np.argmin(trial))]
        test=load(folder/"test.npz");base,extra=front(folder,test)
        np.testing.assert_allclose(base,test["ridge"],atol=1e-11)
        np.testing.assert_allclose(extra,test["open"]-test["sham"],atol=1e-11)
        records[str(folder.relative_to(args.root))]=dict(alpha=alpha,dev_rmse=trial,
            same_direct=errors(base,test),with_first_update=errors(base+alpha*extra,test),
            fixed_unit_gain=errors(base+extra,test))
    studies={}
    for study in sorted({key.split("/")[0] for key in records}):
        rows=[v for k,v in records.items() if k.startswith(study+"/")]
        d=np.array([v["with_first_update"]-v["same_direct"] for v in rows])
        studies[study]=dict(n=len(d),positive_scale=sum(v["alpha"]>0 for v in rows),
            wins=int(sum(d< -1e-12)),ties=int(sum(abs(d)<=1e-12)),macro_difference=float(d.mean()),
            macro_with_update=float(np.mean([v["with_first_update"] for v in rows])))
    args.out.write_text(json.dumps(dict(grid=grid,studies=studies,folds=records),indent=2)+"\n")
if __name__=="__main__":
    main()
