"""Verify the saved flow independently and score direct models with measured-cut input."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply

from fit import CONT, HORIZONS, WIDTH, quantile, read_data


def rms(x, axes):
    return np.sqrt(np.mean(x**2, axis=axes))


def distribution_metrics(pred, truth, cut, cut_truth):
    err = pred[0] - pred[1] - truth[0] + truth[1]
    delta = cut[0] - cut[1] - cut_truth[0] + cut_truth[1]
    return {
        "branch": rms(err, (1, 2)).tolist(),
        "fact": rms(pred - truth, (2, 3)).tolist(),
        "branch_change_from_cut": rms(err - delta, (1, 2)).tolist(),
        "branch_late_change": float(rms(err[1] - err[0], (0, 1))),
        "mean_contrast_approx": rms(err[:, :WIDTH].mean(axis=2), 1).tolist(),
    }


def independent_advance(values, archive, model, plan, start, end):
    weights = (4, 2, 1)
    for origin in np.arange(start, end, .5):
        index = sum(w for w, (l, r) in zip(weights, plan) if l <= origin + .25 < r)
        A = archive[model + "_A"][index]
        C = A + archive[model + "_B"][index]
        aug = np.zeros((WIDTH + 1, WIDTH + 1))
        aug[:WIDTH, :WIDTH] = C
        aug[-1, :WIDTH] = archive[model + "_c"][index]
        center = values.mean(0)
        mu = np.r_[center, 1.]
        deviations = (values - center).T
        for _ in range(2):
            mu = expm_multiply(.25 * aug.T, mu)
            deviations = expm_multiply(.25 * A.T, deviations)
        values = deviations.T + mu[:WIDTH]
    return values


def supervised_ridge(a, fold, data, schedules, plans):
    cut = fold["cut"]
    routes = fold["routes"]
    banned = set(routes if routes[1] != CONT else routes[:1])
    visible = set(fold["training_files"])
    q = {}
    markers = {}
    for n in visible:
        p = (data[n] - a["offset"]) / a["scale"]
        q[n] = quantile(p, a["eval_axes"])
        markers[n] = np.r_[p.mean(0), p.std(0)]

    def features(t, dt, plan, p):
        def exposure(left, right):
            return [max(0., min(right, end) - max(left, start)) for start, end in plan]

        x = np.array([t, dt, *exposure(0., t), *exposure(t, t + dt)])
        return np.r_[x, p]

    examples = defaultdict(set)
    for n, path in schedules.items():
        if n in banned:
            continue
        for dt in HORIZONS:
            for t in path:
                if t + dt not in path:
                    continue
                if any(path[m] not in visible for m in np.arange(t, t + dt + .25, .5)):
                    continue
                r, y = path[t], path[t + dt]
                row = features(t, dt, plans[n], markers[r])
                examples[r, y].add(tuple(row))
    x, y, w = [], [], []
    for (r, t), inputs in examples.items():
        for z in inputs:
            x.append(z)
            y.append((q[t] - q[r]).ravel())
            w.append(1 / len(inputs))
    x = np.asarray(x)
    y = np.asarray(y)
    w = np.asarray(w)
    xc, yc = np.average(x, weights=w, axis=0), np.average(y, weights=w, axis=0)
    x -= xc
    beta = np.linalg.solve(x.T @ (w[:, None] * x) + 2. * np.eye(x.shape[1]), x.T @ (w[:, None] * (y - yc)))
    forecasts = []
    observed = a["cut_measured_particles"]
    root_q = np.array([quantile(p, a["eval_axes"]) for p in observed])
    for n, m, origin in zip(routes, observed, root_q):
        loc = np.r_[m.mean(0), m.std(0)]
        forecasts.append([np.sort(origin + (yc + (features(cut, dt, plans[n], loc) - xc) @ beta).reshape(origin.shape),
                                  axis=-1) for dt in HORIZONS])
    truth = a["truth_quantiles"]
    actual_cut = a["cut_measured_quantiles"]
    persistence = np.repeat(root_q[:, None], 2, axis=1)
    return {"direct_measured": distribution_metrics(np.asarray(forecasts), truth, root_q, actual_cut),
            "persist_measured": distribution_metrics(persistence, truth, root_q, actual_cut),
            "physical_training_pairs": len(examples)}


def verify_fold(a, fold):
    mx = 0.
    count = 0
    cut = float(a["cut"])
    truth = a["truth_quantiles"]
    files = set(fold["files_protected"])
    assert files.isdisjoint(a["train_a"]) and files.isdisjoint(a["train_b"])
    assert len(set(zip(a["train_a"], a["train_b"]))) == fold["training_edges"]
    for key in a.files:
        if not key.endswith("_particles") or key == "cut_measured_particles":
            continue
        variant = key[:-10]
        model, kind = variant.rsplit("_", 1)
        if kind == "open":
            cuts = np.stack([independent_advance(p, a, model, plan, 0., cut)
                             for plan, p in zip(a["actions"], a["roots"])])
            mx = max(mx, float(np.abs(cuts - a[variant + "_cached"]).max()))
            count += cuts.size
        else:
            cuts = a["cut_measured_particles"]
        predicted = np.array([[independent_advance(p, a, model, plan, cut, cut + dt) for dt in HORIZONS]
                              for plan, p in zip(a["actions"], cuts)])
        mx = max(mx, float(np.abs(predicted - a[key]).max()))
        count += predicted.size
        computed = np.array([[quantile(z, a["eval_axes"]) for z in p] for p in predicted])
        mx = max(mx, float(np.abs(computed - a[variant + "_quantiles"]).max()))
        count += computed.size
    for name, published in fold["scores"].items():
        r = distribution_metrics(a[name + "_quantiles"], truth, a[name + "_root_quantiles"],
                                 a["cut_measured_quantiles"])
        for k, stored in published.items():
            mx = max(mx, float(np.abs(np.asarray(r[k]) - stored).max()))
            count += np.size(stored)
    assert mx < 2e-11
    return {"numeric_checks": count, "maximum_absolute_error": mx}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    d = json.loads((args.run / "scores.json").read_text())
    data, paths, plans = read_data(args.source)
    report = {}
    for key, fold in d["folds"].items():
        with np.load(args.run / (key + ".npz"), allow_pickle=False) as archive:
            verification = verify_fold(archive, fold)
            baselines = supervised_ridge(archive, fold, data, paths, plans)
        report[key] = {"verification": verification, **baselines}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
