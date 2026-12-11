"""Attribute changes after a real observation without selecting a gain on held outcomes."""

import json
from pathlib import Path
import sys

import numpy as np


def paired_query_delta(x):
    x=x[:,0]-x[:,1]
    return x-x.mean(axis=-1,keepdims=True)


def calculate(folder):
    report={}
    with np.load(folder/"predictions.npz",allow_pickle=False) as f:
        y=f["truth"][f["held"]]
        r=f["reps"][f["held"]]
        actions={"all":np.arange(y.shape[-1]),"reserved":f["held_queries"]}
        older=f["shift"]
        for subset,include in actions.items():
            k=len(include)
            factor=2*k/(k-1)
            yr=paired_query_delta(y[...,include])
            pred=paired_query_delta(older[...,include])
            residual=yr-pred
            methods={}
            for name in ("shift_observed","shift_update_far_only","shift_swap_observation"):
                delta=paired_query_delta((f[name]-older)[...,include])
                use=2*factor*np.mean(residual*delta,axis=(0,2))
                cost=factor*np.mean(delta**2,axis=(0,2))
                gain=factor*np.mean(residual**2-(residual-delta)**2,axis=(0,2))
                np.testing.assert_allclose(use-cost,gain,atol=1e-13,rtol=0)
                technical=[]
                for i in range(r.shape[-1]):
                    err=paired_query_delta(r[...,include,i])-pred
                    technical.append(factor*np.mean(err**2-(err-delta)**2,axis=(0,2)))
                methods[name]=dict(alignment=use.tolist(), update_cost=cost.tolist(),
                    double_mse_reduction=gain.tolist(),
                    each_technical_read_reduction=np.stack(technical).tolist())
            same=np.max(np.abs(f["shift_observed"][...,include]-f["query_direct_observed"][...,include]))
            report[subset]=dict(observed_vs_observed_direct_max=float(same), methods=methods)
    return report


if __name__=="__main__":
    print(json.dumps({Path(s).name:calculate(Path(s)) for s in sys.argv[1:]},indent=2,allow_nan=False))
