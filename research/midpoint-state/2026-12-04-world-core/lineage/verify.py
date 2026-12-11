"""Rebuild held clone endpoints from cells, inspect attribution, and test label isolation."""
import json
import sys
from pathlib import Path

import numpy as np

from run import coordinates, evaluate


def median_vector(z):
    center = z.mean(0)
    for _ in range(300):
        w = 1 / np.maximum(np.linalg.norm(z-center,axis=1),1e-8)
        updated = np.average(z,axis=0,weights=w)
        if np.linalg.norm(updated-center)<1e-9:
            break
        center = updated
    return center


def check(inpath, root):
    d = dict(np.load(inpath,allow_pickle=False))
    files = dict(np.load(root/"results/predictions.npz",allow_pickle=False))
    report = json.loads((root/"results/scores.json").read_text())
    sums = np.zeros_like(d["target"])
    np.add.at(sums,(d["group"],d["stage"]),d["values"].astype(float))
    means = sums/np.maximum(d["count"][...,None],1)
    f, count = d["fold"], d["count"]
    seen = (count[:,3:] > 0).all(1)
    truth = means[:,3]-means[:,4]
    gemed = np.zeros_like(truth)
    delta, leak = [], []
    for fold in np.unique(f):
        train,test = np.flatnonzero(f!=fold),np.flatnonzero(f==fold)
        gemed[test] = median_vector(truth[train[seen[train]]])
        changed = dict(d)
        vals = d["values"].copy()
        mask = np.isin(d["group"],test) & (d["stage"]>0)
        vals[mask] = np.flip(vals[mask],axis=1) + 10
        changed["values"] = vals
        k,reg = report["selection"][fold]["open"]
        p,m = coordinates(changed,train,k)
        pred = evaluate(p,m,count,train,test,reg,True)
        leak.append(float(np.max(np.abs(files["open"][test]-pred["open"]))))
    measured = seen & (count[:,1:3]>0).all(1)
    matched = {}
    for name,scores in report["metrics"].items():
        y = files[name]
        ids = seen & np.isfinite(y).all((1,2))
        b = y[:,0]-y[:,1]
        val = (np.linalg.norm((b-truth)[ids],axis=1)/np.sqrt(truth.shape[1])).mean()
        delta.append(abs(val-scores["branch"]))
        matched[name] = float((np.linalg.norm((b-truth)[measured],axis=1)/np.sqrt(truth.shape[1])).mean())
    summary = {"poison_max":max(leak),"raw_branch_score_max_diff":max(delta),
               "n_measured":int(measured.sum()),"complete_subset":matched,
               "geometric_median":float(np.linalg.norm((gemed-truth)[seen],axis=1).mean()/np.sqrt(truth.shape[1])),
               "fractional_map_folding":float(np.max(np.abs(files["open"]-files["collapsed"]))),
               "origin_cells_counts":{int(n):int(np.sum(seen & (count[:,0]==n))) for n in np.unique(count[:,0])}}
    assert max(leak)<1e-10 and max(delta)<1e-6
    (root/"verification.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    check(Path(sys.argv[1]),Path(sys.argv[2]))
