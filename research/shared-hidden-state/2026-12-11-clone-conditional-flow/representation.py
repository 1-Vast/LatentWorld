"""Probe predictive sufficiency of compact versus richer measured day-2 RNA."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from conditional_flow import read_rna, simplex
from larry import emp_fate, moment, pack


MODELS = ("count", "two_dimensional_gaussian", "full_marker_marginals", "supervised_rank_2")
PENALTIES = (.1, 1., 10., 100.)


def features(data, learn, cases):
    lists = [data.groups[clone,0] for clone in cases]
    training = np.concatenate([data.groups[clone,0] for clone in learn])
    raw = data.coords.astype(float)
    center = raw[training].mean(0)
    scale = np.maximum(raw[training].std(0), .15)
    x = (raw-center) / scale
    w, axes = np.linalg.eigh(x[training].T @ x[training])
    subspace = axes[:, -2:]
    assert w[-2] > 0
    low = x @ subspace
    low /= low[training].std(0)
    prior = moment(low[training])[1]
    low_features = np.stack([pack(moment(low[ids], prior)) for ids in lists])
    variance = x[training].var(0)
    means = np.stack([x[ids].mean(0) for ids in lists])
    diag = np.stack([(np.sum((x[ids]-m)**2,axis=0)+2*variance)/(len(ids)+2) for ids,m in zip(lists,means)])
    counts = np.log1p(np.array([len(ids) for ids in lists]))[:, None]
    full = np.c_[means, np.log(np.maximum(diag, 1e-4)), counts]
    return {"count": counts, "two_dimensional_gaussian": np.c_[low_features,counts],
            "full_marker_marginals": full, "supervised_rank_2": full}


def brier(pred, truth):
    return float(np.mean(1 + np.sum(pred**2 - 2*pred*truth, axis=-1)))


def predict(train, truth, test, penalty, rank):
    location = train.mean(0)
    scale = np.maximum(train.std(0),.05)
    x = (train - location) / scale
    y = truth.reshape(len(truth), -1)
    average = y.mean(0)
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    whitened = (s / np.sqrt(s*s + penalty))[:,None] * (u.T @ (y-average))
    if rank:
        _, _, query_basis = np.linalg.svd(whitened, full_matrices=False)
        selected = query_basis[:rank]
        whitened = (whitened @ selected.T) @ selected
    matrix = (vh.T / np.sqrt(s*s + penalty)) @ whitened
    output = ((test-location)/scale) @ matrix + average
    return simplex(output.reshape(-1, *truth.shape[1:])), matrix


def merge_metrics(pred, truth):
    pred = simplex(pred)
    true_difference = truth[:,0] - truth[:,1]
    err = pred[:,0] - pred[:,1] - true_difference
    return {"log_score": float(-np.mean(np.sum(truth*np.log(pred),axis=-1))),
            "brier": brier(pred, truth), "double_arm_rmse": float(np.sqrt(np.mean(err*err)))}


def run(source, cache, out):
    out.mkdir(parents=True, exist_ok=True)
    raw, _ = read_rna(source, cache)
    clones = sorted(c for c,s in raw.groups if s == 0 and (c,2) in raw.groups and (c,4) in raw.groups)
    order = sorted(clones, key=lambda c:sha256(f"larry-v1-{c}".encode()).digest())
    folds = [f.tolist() for f in np.array_split(order,5)]
    truth = {c: np.array([emp_fate(raw, raw.groups[c, k]) for k in (2,4)]) for c in clones}
    rows, archives = [], []
    for outer_jobs, test in enumerate(folds):
        inner = [f for i,f in enumerate(folds) if i != outer_jobs]
        allowed = [c for group in inner for c in group]
        accumulated = {m:np.zeros(len(PENALTIES)) for m in MODELS}
        for i, val in enumerate(inner):
            learning = [c for j, group in enumerate(inner) if j != i for c in group]
            arrays = features(raw, learning, learning+val)
            a, b = np.array([truth[c] for c in learning]), np.array([truth[c] for c in val])
            for model, data in arrays.items():
                for j, penalty in enumerate(PENALTIES):
                    p, _ = predict(data[:len(a)], a, data[len(a):], penalty, 2 if model == "supervised_rank_2" else None)
                    accumulated[model][j] += brier(p, b)
        a, b = np.array([truth[c] for c in allowed]), np.array([truth[c] for c in test])
        outputs = {"common": np.broadcast_to(a.mean(0), b.shape)}
        chosen = {m:PENALTIES[np.argmin(v)] for m,v in accumulated.items()}
        parameters = {}
        for model, data in features(raw, allowed, allowed+test).items():
            p, matrix = predict(data[:len(a)], a, data[len(a):], chosen[model], 2 if model == "supervised_rank_2" else None)
            outputs[model] = p
            parameters[model] = matrix.tolist()
        rows.append((outputs, b))
        archives.append({"test_clones": test, "truth": b.tolist(), "predictions": {m:p.tolist() for m,p in outputs.items()},
                         "penalties": chosen, "parameters": parameters})
    y = np.concatenate([b for _,b in rows])
    results = {name:merge_metrics(np.concatenate([p[name] for p,_ in rows]),y) for name in ("common",*MODELS)}
    np.testing.assert_allclose(results["common"]["double_arm_rmse"], .29008131, atol=1e-4)
    report = {"learning_and_test": [list(r["test_clones"]) for r in archives], "scores": results}
    (out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "complete.json").write_text(json.dumps(archives, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for filename in ("source", "cached_data", "out"):
        cli.add_argument(filename, type=Path)
    args = cli.parse_args()
    run(args.source, args.cached_data, args.out)
