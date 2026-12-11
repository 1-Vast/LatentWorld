"""Independently replay the stored DLA states by Poisson uniformization."""
import argparse
import json
from pathlib import Path

import numpy as np


def uniformize(q, duration):
    lam = np.max(-np.diag(q))
    jump = np.eye(len(q)) + q / lam
    weight = np.exp(-duration * lam)
    power = np.eye(len(q))
    out = weight * power
    for k in range(1, 180):
        power = power @ jump
        weight *= duration * lam / k
        out += weight * power
    if abs(out.sum(axis=1) - 1).max() >= 2e-12:
        raise ValueError("Insufficient Poisson tail precision")
    return out


def projection(n):
    c = np.eye(4)
    if n == 5:
        c = np.vstack([c, c[0]])
    return c


def replay_fold(file, recorded):
    comparisons = []
    with np.load(file, allow_pickle=False) as a:
        routes = a["routes"].tolist()
        hidden = a["target_route"].tolist()
        assert hidden in routes and hidden not in a["train_routes"].tolist()
        truth = a["truth"]
        index = routes.index(hidden)
        continuation = routes.index([hidden[0], hidden[0]])
        comp = a["pred_coarse"]
        comparisons.append(np.max(abs(comp - a["pred_phase_tied"])))
        coarse_q = a["Q_coarse"]
        c = projection(5)
        ex = a["Q_phase_tied"] @ c - c @ coarse_q
        comparisons.append(np.max(abs(ex)))
        lifts = {}
        for key in (v[2:] for v in a.files if v.startswith("Q_")):
            q = a["Q_" + key]
            diag = np.eye(q.shape[-1], dtype=bool)
            assert np.min(q[:, ~diag]) >= 0
            comparisons.append(np.max(abs(q.sum(axis=2))))
            maps = np.array([uniformize(g, 1.) for g in q])
            co = projection(q.shape[-1])
            ini = a["start_" + key]
            cut = a["cut_" + key]
            mod = ini @ maps
            comparisons.append(np.max(abs(mod - cut)))
            suffix = np.array([[cut[head] @ maps[end] @ co, cut[head] @ uniformize(q[end], 2.) @ co]
                               for head, end in routes]).transpose(0, 2, 1, 3)
            comparisons.append(np.max(abs(suffix - a["pred_" + key])))
            for ith, g in enumerate(q):
                split = uniformize(g, 0.35) @ uniformize(g, 0.65)
                comparisons.append(np.max(abs(split - maps[ith])))
            if key == "phase":
                for z in ("phase_clear", "phase_swap", "phase_updated"):
                    p = a["cut_" + z]
                    target = a["cut_truth"] if z.endswith("updated") else cut @ co
                    comparisons.append(np.max(abs(p @ co - target)))
                    pred = np.array([[p[i] @ maps[j] @ co, p[i] @ uniformize(q[j], 2.) @ co]
                                     for i, j in routes]).transpose(0, 2, 1, 3)
                    comparisons.append(np.max(abs(pred - a["pred_" + z])))
                lifts = {
                    "separation": [float(np.linalg.norm((maps[j, 0] - maps[j, 4]) @ co)) for j in (0, 1)],
                    "D4_hidden_ratios": (cut[..., 4] / (cut[..., 0] + cut[..., 4])).tolist(),
                    "change_when_cleared": np.sqrt(np.mean((a["pred_phase"] - a["pred_phase_clear"])**2,
                                                           axis=(1, 3))).tolist(),
                }
        actual_branch = truth[index] - truth[continuation]
        for model, metrics in recorded.items():
            target = "pred_" + model
            delta = (a[target][index] - a[target][continuation]) if target in a.files else 0
            error = np.sqrt(np.mean((delta - actual_branch)**2, axis=(0, 2)))
            comparisons.append(np.max(abs(error - metrics["branch_rmse"])))
    max_error = max(comparisons)
    assert max_error < 3e-12
    return {"checks": len(comparisons), "max_absolute_error": float(max_error), **lifts}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    scores = json.loads((args.run / "scores.json").read_text())
    print(json.dumps({k: replay_fold(args.run / f"{k}.npz", fold["metrics"])
                      for k, fold in scores["folds"].items()}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
