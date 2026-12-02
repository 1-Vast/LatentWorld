"""Forecast population RNA at 24/48 h from a standardized 64-gene Cuomo origin."""
import argparse
from pathlib import Path

import numpy as np


def forecast(model, source, genes, route="open"):
    """Run a frozen route using only normalized RNA and its ordered feature names."""
    if route not in ("open", "direct", "same_direct"):
        raise ValueError("Unknown route")
    x = np.asarray(source, dtype=float)
    if not np.array_equal(genes, model["genes"]):
        raise ValueError("Supply the original 64 genes in frozen order")
    if x.ndim != 2 or not len(x) or x.shape[1] != len(genes) or not np.isfinite(x).all():
        raise ValueError("Expected a finite [population, gene] RNA array")
    if not (np.allclose(x.mean(1), 0, atol=1e-5) and np.allclose(x.std(1), 1, atol=1e-5)):
        raise ValueError("Standardize each 64-gene RNA origin to mean zero and population SD one")

    reference, basis = model["reference"], model["basis"]
    origins = np.arange(len(reference)-2)
    delta = (x[:,None]-model["clock_reference"][origins])/model["clock_scale"]
    distance = np.einsum("nsg,gh,nsh->ns", delta, model["clock_metric"], delta)
    logp = -distance/(2*x.shape[1]*float(model["temperature"]))
    p = np.exp(logp-logp.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    head = "direct" if route == "direct" else "open"
    scale = model[head+"_scale"]
    steps = (1,1) if route == "open" else (2,)
    predictions = [[] for _ in steps]
    for s in origins:
        residual = x-reference[s]
        z = residual@basis
        tail = residual-z@basis.T
        for i, h in enumerate(steps):
            bend = scale*np.tanh(z/scale)-z
            z = z@model[f"{head}_map{h}"][s]+bend*model[f"{head}_bend{h}"][s]
            tail = tail*float(model["tail"])**h
            s += h
            y = reference[s]+z@basis.T+tail
            centered = y-y.mean(axis=1, keepdims=True)
            norm = centered/np.maximum(centered.std(axis=1, keepdims=True), 1e-8)
            alpha = float(model["radius"])
            predictions[i].append((1-alpha)*y+alpha*norm)
    result = np.stack([np.einsum("ns,sng->ng",p,np.stack(a)) for a in predictions], axis=1)
    return dict(prediction=result, origin_probability=p, elapsed_hours=24*np.cumsum(steps), genes=genes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path(__file__).resolve().parent/"model/weights.npz")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--route", choices=("open","direct","same_direct"), default="open")
    args = ap.parse_args()
    with np.load(args.model, allow_pickle=False) as model, np.load(args.input, allow_pickle=False) as data:
        np.savez_compressed(args.out, **forecast(model,data["source"],data["genes"],args.route))
