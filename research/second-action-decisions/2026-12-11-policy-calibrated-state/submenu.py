"""Exact restricted-menu policy under whole-lineage and action-family holdouts."""
import argparse
import hashlib
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np

TOL = 1e-10
OPTIONS = ("common", "direct", "direct_full", "open", "skip", "swap", "restart")


def ranking(x):
    indices = np.argsort(-x, kind="stable")
    val = x[indices]
    begin = 0
    groups = []
    for j in range(len(indices) + 1):
        if j == len(indices) or val[begin] - val[j] > TOL:
            groups.append(indices[begin:j])
            begin = j
    return groups


def uniform_top(x, menu, reads):
    """Tie-averaged best rank under a uniformly selected feasible menu."""
    n = len(menu)
    native = np.array([comb(n - rank - 1, reads - 1) / comb(n, reads)
                       if rank + reads <= n else 0. for rank in range(n)])
    ranks = ranking(x[menu])
    prediction = np.zeros(len(x))
    i = 0
    for block in ranks:
        prediction[menu[block]] = native[i:i + len(block)].mean()
        i += len(block)
    assert np.isclose(prediction.sum(), 1., atol=1e-12, rtol=0)
    return prediction


def exact_pairs(x, menu):
    p = np.zeros(len(x))
    for a, b in combinations(menu, 2):
        d = x[a] - x[b]
        a_w = (float(d >= -TOL) + float(d > TOL)) / 2.
        p[a] += a_w
        p[b] += 1. - a_w
    return p / comb(len(menu), 2)


def stage_buckets(actions):
    order = sorted(actions, key=lambda v: hashlib.sha256(("fivephase/v1/" + v).encode()).digest())
    by = {v: i % 4 for i, v in enumerate(order)}
    return np.array([by[x] for x in actions])


def score(weights, oracle, reps, row, line, methods):
    realized = reps.mean(2)
    usable = np.unique(row)
    i = np.searchsorted(usable, row)
    active = reps[usable]
    names = np.unique(line[row])
    lin_group = line[usable]
    lin_count = {n: np.count_nonzero(lin_group == n) for n in names}
    n_rep = np.bincount(i)
    weight = np.array([1 / lin_count[n] for n in lin_group]) / len(names)
    max_exp = np.sum(oracle * realized[row], axis=1)
    regret = max_exp[None, :] - np.einsum("krd,rd->kr", weights, realized[row])
    direct = weights[methods.index("direct_full")]
    results = {}
    for key, prediction, r in zip(methods, weights, regret):
        g = np.zeros((len(usable), active.shape[1]))
        np.add.at(g, i, prediction - direct)
        g *= (weight / n_rep)[:, None]  # Physical row counted once per lineage and reassay.
        value = np.sum(g * realized[usable])
        one = g * active.min(2)
        two = g * active.max(2)
        common_replicate = np.einsum("id,idk->ik", g, active)
        results[key] = {
            "mean_regret": float(np.sum(weight * np.bincount(i, weights=r) / n_rep)),
            "gain_over_direct_full": float(value),
            "technical_gain_range": [float(np.minimum(one, two).sum()), float(np.maximum(one, two).sum())],
            "same_column_range": [float(common_replicate.min(1).sum()), float(common_replicate.max(1).sum())],
            "gain_per_lineage": {n: float(np.sum(g[lin_group == n] * realized[usable][lin_group == n]) * len(names))
                                 for n in names},
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with np.load(args.panel, allow_pickle=False) as p:
        line, stage, drug, reps = (p[k] for k in ("ids", "stage", "actions", "rep"))
    with np.load(args.archive, allow_pickle=False) as f:
        row = f["test"]
        family = np.array([s.rstrip("0123456789") for s in stage])
        mask = ((np.searchsorted(np.unique(family), family)[:, None] + stage_buckets(drug)[None, :]) % 4)[row]
        mask = mask == f["combo_fold"][:, None]
        assert np.all(mask.sum(1) == 12)
        for name in OPTIONS:
            assert np.array_equal(np.isfinite(f[name]), mask)
        arr = np.stack([f[k] for k in OPTIONS])
    menus = [np.flatnonzero(v) for v in mask]
    actual = reps.mean(2)
    answer = {"rows": len(np.unique(row)), "lineages": len(np.unique(line[row])),
              "prediction_menus": len(row), "methods": OPTIONS,
              "panel_sha256": hashlib.sha256(args.panel.read_bytes()).hexdigest(),
              "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(), "scores": {}}
    args.out.mkdir(parents=True, exist_ok=False)
    for k in (2, 3, 6, 12):
        probs = np.array([[uniform_top(x, m, k) for x, m in zip(model, menus)] for model in arr])
        certain = np.array([uniform_top(actual[i], m, k) for i, m in zip(row, menus)])
        if k == 2:
            for j in range(len(arr)):
                brute = np.array([exact_pairs(x, m) for x, m in zip(arr[j], menus)])
                np.testing.assert_allclose(brute, probs[j], atol=2e-14, rtol=0)
        answer["scores"][str(k)] = score(probs, certain, reps, row, line, OPTIONS)
        np.savez_compressed(args.out / f"menu_{k}.npz", probabilities=probs, oracle=certain, test_rows=row, mask=mask)
    (args.out / "scores.json").write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
