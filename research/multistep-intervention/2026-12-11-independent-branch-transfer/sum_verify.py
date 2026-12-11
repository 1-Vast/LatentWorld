"""Audit the SUM-seq donor and two-route holdout using the published per-nucleus panel."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def same(a, b, label, atol=2e-9):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.allclose(a, b, atol=atol, rtol=2e-8):
        raise ValueError(f"{label} differs: shapes {a.shape}, {b.shape}")


def raw_groups(panel):
    with np.load(panel, allow_pickle=False) as p:
        donors, di = np.unique(p["donor"], return_inverse=True)
        histories, hi = np.unique(p["history"], return_inverse=True)
        action, ids, rank = p["action"], p["cell"], p["rank"]
        if (len(donors), len(histories), len(np.unique(ids))) != (3, 6, len(rank)):
            raise ValueError("Unexpected donor, history or unique cell count")
        if rank.shape != (len(ids), 5) or not np.array_equal(action, p["time_label"] == "5d4h"):
            raise ValueError("Time or marker axis differs")
        score = 1 - (rank - 1) / (len(ids) - 1)
        same(score, p["score"], "archived score from author rank")
    groups = {}
    for d in range(3):
        for h in range(6):
            for a in (0, 1):
                take = (di == d) & (hi == h) & (action == a)
                if not take.any():
                    raise ValueError(f"Empty well {(d, h, a)}")
                groups[d, h, a] = ids[take], score[take]
    return donors, histories, groups


def empirical(scores, cuts):
    # One right-sided search per program includes every nucleus tied at the threshold.
    return np.concatenate([np.searchsorted(np.sort(v), t, side="right") / len(v)
                           for v, t in zip(scores.T, cuts)])


def audit_cuts(groups, allowed, cuts):
    # Quantiles are inverse CDF events, with equal mass per well. At an exact jump,
    # finite summation can select the next support point. Check that boundary explicitly.
    qs = np.array([0.25, 0.5, 0.75])
    if cuts.shape != (5, 3) or not np.isfinite(cuts).all():
        raise ValueError("Invalid cut matrix")
    for j, t in enumerate(cuts):
        before, through = [], []
        for key in allowed:
            v = np.sort(groups[key][1][:, j])
            before.append(np.searchsorted(v, t, side="left") / len(v))
            through.append(np.searchsorted(v, t, side="right") / len(v))
        left, right = np.mean(before, axis=0), np.mean(through, axis=0)
        if np.any(left > qs + 2e-11) or np.any(right < qs - 2e-11) or np.any(right <= left):
            raise ValueError(f"Not an observed balanced training quantile on marker {j}")


def heldout_mutation(groups, allowed):
    changed = dict(groups)
    for key, (ids, x) in groups.items():
        if key not in allowed:
            # A value on the legal score scale, independent of the actual held cells.
            d, h, a = key
            y = np.where((np.arange(len(x))[:, None] + np.arange(5) + d + h + a) % 2, 0., 1.)
            changed[key] = (ids, y)
    return changed


def balanced_rmse(error):
    # Each held donor supplies exactly 15 distinct unordered history pairs.
    return float(np.sqrt(np.mean(np.square(error))))


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def audit(args, engine):
    donors, histories, groups = raw_groups(args.panel)
    f = load_npz(args.run / "folds.npz")
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    methods = f["method"].astype(str).tolist()
    if not np.array_equal(f["donors"], donors) or not np.array_equal(f["histories"], histories):
        raise ValueError("Archive index labels differ from the author panel")
    folds = len(f["donor_index"])
    if f["pred"].shape != (folds, len(methods), 2, 15) or f["truth"].shape != (folds, 2, 15):
        raise ValueError("Archive does not contain two ordered arm differences per fold")
    if len(set(methods)) != len(methods):
        raise ValueError("Duplicate method")
    truth = np.empty_like(f["truth"], dtype=float)
    keys = set()
    cache = {}
    max_refit_change = 0.
    for i, (phase, donor, pair) in enumerate(zip(f["phase"].astype(str), f["donor_index"], f["pair_index"])):
        d = int(donor)
        p = tuple(map(int, pair))
        key = phase, d, p
        if key in keys or p != tuple(sorted(p)):
            raise ValueError(f"Duplicate or unsorted holdout {key}")
        keys.add(key)
        train = [u for u in range(3) if u != d]
        same(sorted(f["train_donor"][i]), train, "held donor exclusion")
        complete = [h for h in range(6) if phase == "seen" or h not in p]
        allowed = {k for k in groups if k[0] in train and (k[2] == 0 or k[1] in complete)}
        if len(allowed) != (24 if phase == "seen" else 20):
            raise ValueError("Unexpected number of allowed training wells")
        cuts = f["cuts"][i]
        audit_cuts(groups, sorted(allowed), cuts)
        c = {k: empirical(v, cuts) for k, (_, v) in groups.items()}
        truth[i] = [c[d, h, 1] - c[d, h, 0] for h in p]
        same(f["truth"][i], truth[i], "two observed branch differences")
        x = np.stack([np.mean([c[u, h, 0] for u in train], axis=0) for h in range(6)])
        delta = np.stack([np.mean([c[u, h, 1] - c[u, h, 0] for u in train], axis=0)
                          for h in complete])
        pred = dict(zip(methods, f["pred"][i]))
        same(pred["zero"], np.zeros((2, 15)), "zero baseline")
        same(pred["common"], np.repeat(delta.mean(axis=0)[None, :], 2, axis=0), "common baseline")
        schedule = [delta[complete.index(h)] if h in complete else delta.mean(0) for h in p]
        same(pred["schedule_mean"], schedule, "allowed schedule means")
        same(pred["flow_future_swap_history"], pred["flow_future"][::-1], "whole-history swap")
        fit_key = d, tuple(complete)
        if fit_key not in cache:
            modified = heldout_mutation(groups, allowed)
            altered_cuts = engine.cutpoints(modified, train, complete)
            xr, dr = engine.profile(modified, train, complete, altered_cuts)
            cache[fit_key] = altered_cuts, xr, dr, engine.fit_methods(xr, dr, complete)
        altered_cuts, xr, dr, refit = cache[fit_key]
        same(altered_cuts, cuts, "held-data mutation changed training thresholds")
        same(xr, x, "background must use training control wells only")
        same(dr, delta, "paired fit must use allowed stimulated wells only")
        for name, model in refit.items():
            counterfactual = np.stack([model.branch(xr[h]) for h in p])
            same(counterfactual, pred[name], f"{name} refit after held-data mutation")
            max_refit_change = max(max_refit_change, float(np.max(np.abs(counterfactual - pred[name]))))
        complete_key = "_".join(map(str, complete))
        weight = load_npz(args.run / "weights" / f"{d}_{complete_key}_flow_future.npz")
        same(weight["center"], x.mean(axis=0), "training-only center")
        state = (x[list(p)] - weight["center"]) @ weight["basis"]
        same(state, f["states"][i], "two reusable history states")
        same(state @ weight["delta_w"] + weight["delta_bias"], pred["flow_future"],
             "one action interval from archived training parameters")
        centered = x - x.mean(0)
        complete_x = x[complete] - x[complete].mean(0)
        cross = complete_x.T @ (delta - delta.mean(0))
        gram, response = centered.T @ centered, cross @ cross.T
        matrix = gram/max(np.trace(gram), 1e-15) + response/max(np.trace(response), 1e-15)
        b = weight["basis"]
        same(b.T @ b, np.eye(2), "rank-two state")
        same(np.trace(b.T @ matrix @ b), np.linalg.eigvalsh(matrix)[-2:].sum(),
             "leading predictive subspace from allowed histories", atol=5e-9)
    expected = {(phase, d, pair) for phase in ("blocked", "seen") for d in range(3)
                for pair in combinations(range(6), 2)}
    if keys != expected:
        raise ValueError(f"Missing or extra folds: {keys.symmetric_difference(expected)}")
    scores = {}
    for phase in ("blocked", "seen"):
        take = f["phase"].astype(str) == phase
        scores[phase] = {}
        for m, name in enumerate(methods):
            err = f["pred"][take, m] - truth[take]
            double_err = err[:, 0] - err[:, 1]
            scores[phase][name] = {}
            for metric, error in (("double_rmse", double_err), ("branch_rmse", err)):
                value = balanced_rmse(error)
                same(value, summary[phase][name][metric], f"{phase}/{name}/{metric}")
                by_donor = [balanced_rmse(error[f["donor_index"][take] == d]) for d in range(3)]
                if metric == "double_rmse":
                    recorded = summary[phase][name]["donor_double_rmse"]
                    same(by_donor, [recorded[str(d)] for d in donors], "donor-level RMSE")
                scores[phase][name][metric] = {"value": value, "by_donor": by_donor}
    return {"independent_units": donors.tolist(), "histories": histories.tolist(),
            "wells": len(groups), "nuclei": sum(len(ids) for ids, _ in groups.values()),
            "folds_per_phase": 45, "mutated_folds": len(keys), "distinct_perturbed_fits": len(cache),
            "max_abs_mutation_refit_prediction_difference": max_refit_change, "scores": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import sum_flow
    report = audit(args, sum_flow)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    print(f"Verified {report['mutated_folds']} folds for {len(report['independent_units'])} donors")


if __name__ == "__main__":
    main()
