"""Freeze a development-only axis inclusion rule and evaluate the intervened midpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from increment import predict

def arrays(file):
    with np.load(file,allow_pickle=False) as a:
        return {k:a[k] for k in a.files}

def macro(loss, units):
    return float(np.mean([np.mean(loss[units==g]) for g in np.unique(units)]))

def subset_prediction(pred, keep):
    # The fitted second step is affine in its midpoint for each start hypothesis.
    contribution=pred["open"][:,None,:]-pred["no_axis"]
    np.testing.assert_allclose(contribution.sum(1)+pred["sham"],pred["open"],atol=1e-10)
    return pred["sham"]+contribution[:,keep].sum(1)

def freeze(folder):
    q=arrays(folder/"dev.npz"); model=arrays(folder/"open_model.npz")
    axes=model["axes"];g=q["groups"]
    errs=[]
    for j,other in [(0,1),(1,0)]:
        x=q["origin_plates"][:,j]
        delta=q["mid_plates"][:,other]-q["origin_plates"][:,other]
        mask=np.isfinite(x[:,0]) & np.isfinite(delta[:,0])
        pred=predict(model,x[mask])
        expected=(delta[mask]-pred["drift24"])@axes
        extra=pred["extra24"]@axes
        errs.append([macro(expected[:,k]**2-(expected[:,k]-extra[:,k])**2,g[mask])
                     for k in range(axes.shape[1])])
    gain24=np.mean(errs,axis=0)
    pred=predict(model,q["x0"],ablate=True)
    e=np.mean((pred["open"]-q["y"])**2,axis=1)
    gain48=np.array([macro(np.mean((y-q["y"])**2,axis=1)-e,g) for y in pred["no_axis"].transpose(1,0,2)])
    keep=(gain24>0)&(gain48>0)
    lock=dict(keep=keep.tolist(),gain24=gain24.tolist(),gain48=gain48.tolist(),
              model_sha256=hashlib.sha256((folder/"open_model.npz").read_bytes()).hexdigest())
    (folder/"gate.json").write_text(json.dumps(lock,indent=2)+"\n")

def evaluate(folder):
    q=arrays(folder/"test.npz")
    lock=json.loads((folder/"gate.json").read_text())
    assert lock["model_sha256"]==hashlib.sha256((folder/"open_model.npz").read_bytes()).hexdigest()
    keep=np.array(lock["keep"],dtype=bool)
    out=subset_prediction(q,keep)
    np.savez_compressed(folder/"gate.npz",prediction=out,keep=keep)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=["develop","evaluate"])
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    dirs=sorted(x.parent for x in args.out.glob("*/*/freeze.json"))
    if not dirs:raise ValueError("No frozen folds")
    for fold in dirs:
        (freeze if args.phase=="develop" else evaluate)(fold)
    print(len(dirs),"axis selections",args.phase)
