"""Poison all withheld targets; refit to test isolation and reproducibility."""
import argparse
import json
from pathlib import Path

import numpy as np

from run import run, FIT


def verify(data, parent):
    perturbed = parent/"isolation-input"
    check = parent/"isolation-fit"
    perturbed.mkdir(exist_ok=True)
    check.mkdir(exist_ok=True)
    with np.load(data/"sctie.npz") as a:
        items = {k:a[k] for k in a.files}
    group = items["group"]
    x = items["x"]
    rng=np.random.default_rng(245)
    held = ~np.isin(group,FIT)
    ix=np.ix_(held,np.arange(0,x.shape[1],4))
    x[ix]=rng.normal(100.,3.,size=x[ix].shape)
    late=np.char.startswith(group,"6-")
    x[late]=rng.normal(100.,3.,size=x[late].shape)
    np.savez_compressed(perturbed/"sctie.npz",**items)
    with np.load(data/"motif.npz") as a:
        items = {k:a[k] for k in a.files}
    items["a"][late] = rng.normal(100.,3.,size=items["a"][late].shape)
    np.savez_compressed(perturbed/"motif.npz",**items)
    run(perturbed,check)
    covered, max_diff = {}, 0.
    for f in ("predictions.npz","clocks.npz"):
        with np.load(parent/f) as p, np.load(check/f) as q:
            assert set(p.files)==set(q.files)
            covered[f]=len(p.files)
            for k in p:
                diff=float(np.max(np.abs(p[k]-q[k])))
                max_diff=max(max_diff,diff)
                assert np.array_equal(p[k],q[k]), (f,k,diff)
    receipt=dict(arrays=covered,max_abs_difference=max_diff,
        replaced_held_scored_gene_rows=int(held.sum()),replaced_D6_both_modalities=int(late.sum()))
    (parent/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt)
    if (parent/"auxiliary-predictions.npz").exists() and (parent/"time-control-predictions.npz").exists():
        from auxiliary import compare
        from time_control import control
        compare(perturbed,check)
        control(perturbed,check)
        files=["auxiliary-predictions.npz","time-control-predictions.npz"]
        if (parent/"root-control-predictions.npz").exists():
            from root_control import check as check_root
            check_root(perturbed,check)
            files.append("root-control-predictions.npz")
        counts={}
        for f in files:
            with np.load(parent/f) as p,np.load(check/f) as q:
                assert set(p.files)==set(q.files) and all(np.array_equal(p[k],q[k]) for k in p)
                counts[f]=len(p.files)
        (parent/"extra-verification.json").write_text(json.dumps(dict(array_counts=counts,max_difference=0)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--run",required=True,type=Path)
    a=p.parse_args()
    verify(a.data,a.run)
