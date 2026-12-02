"""Tune the raw-RNA ridge entirely within the permitted paired anchor set."""

import argparse
import json

import numpy as np

from run import ROOT, anchor_pool, compact_scores, ridge, standardize


def tune_loo(x, y):
    y0 = y - y.mean(0)
    u, singular, _ = np.linalg.svd(x-x.mean(0), full_matrices=False)
    dim_energy = singular**2
    coeff = u.T @ y0
    square = u**2
    score = {}
    for alpha in (1, 10, 100, 1000):
        leverage = dim_energy/(dim_energy + alpha)
        residual = y0 - (u * leverage) @ coeff
        adjustment = 1 - 1/len(x) - square @ leverage
        score[alpha] = float(np.sqrt(np.mean((residual/adjustment[:, None])**2)))
    return min(score, key=score.get), score


def evaluate(name):
    with np.load(ROOT / "data" / f"{name}.npz", allow_pickle=False) as data:
        train, test = data["split"] == "train", data["split"] == "test"
        x, a, group = standardize(data["x"], train)[0], standardize(data["a"], train)[0], data["group"]
    local = np.flatnonzero(train)
    true, wrong = anchor_pool(group[train])
    results = {}
    for tag, xr, ar in [("ridge10", local[true], local[true]),
                        ("ridge10shuffle", local[true], local[wrong]), ("ridge100", local, local)]:
        alpha, cv = tune_loo(x[xr], a[ar])
        predicted = ridge(x[xr], a[ar], alpha).predict(x[test])
        test_scores = compact_scores(predicted, a[test], group[test])
        results[tag] = {"alpha": alpha, "anchor_loo_rmse": cv, "n_anchors": len(xr),
                        "test_rmse": test_scores, "macro_rmse": float(np.mean(list(test_scores.values())))}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="*", default=["sctie", "pbmc", "bmmc", "pbmc_transfer", "dynavelo_motif"])
    args = parser.parse_args()
    rows = {panel: evaluate(panel) for panel in args.panels}
    (ROOT / "evidence" / "anchor-budget.json").write_text(json.dumps(rows, indent=2) + "\n")
