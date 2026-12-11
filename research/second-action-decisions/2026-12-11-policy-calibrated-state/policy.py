"""Nested, technical-range-aware policy calibration using frozen CHLA-9 query folds."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from shift import calibrate, partition


GRID = np.linspace(0, 1, 9)
TOL = 1e-12
STAGES = {"VDC3": 1, "EC3": 2}
MODES = {
    "open": ("rna_direct", "shift", "shift_swap_increment", "shift_skip_increment"),
    "updated": ("rna_direct_observed", "shift_observed", "shift_swap_observation", "shift"),
}


def menu_policy(score, menus):
    compared = score[:, menus]
    top = np.max(compared, axis=2, keepdims=True)
    pick = (top - compared <= TOL).astype(float)
    pick /= pick.sum(2, keepdims=True)
    return pick


def drug_weights(policy, menus, drugs):
    p = np.zeros((len(policy), drugs))
    for k in range(menus.shape[1]):
        for line in range(len(policy)):
            np.add.at(p[line], menus[:, k], policy[line, :, k] / len(menus))
    return p


def technical_support(reps, menus):
    # True direction relative to the first drug, requiring every technical
    # observation of that drug to exceed every observation of the other.
    lo = reps.min(2)[:, menus]
    hi = reps.max(2)[:, menus]
    above = lo[..., 0] > hi[..., 1] + TOL
    below = lo[..., 1] > hi[..., 0] + TOL
    return above.astype(int) - below.astype(int)


def interval(weights, repeats):
    low = repeats.min(2)
    high = repeats.max(2)
    product_a, product_b = weights * low, weights * high
    return np.stack([np.minimum(product_a, product_b).sum(1),
                     np.maximum(product_a, product_b).sum(1)], axis=1)


def compare(policy, ctrl, menus, repeats):
    w = drug_weights(policy, menus, repeats.shape[1]) - drug_weights(ctrl, menus, repeats.shape[1])
    return ((w * repeats.mean(2)).sum(1), interval(w, repeats))


def training_gate(predict, source_reps, menus):
    ctrl = menu_policy(predict[:, 0], menus)
    info = []
    for lam in GRID:
        score = (1 - lam) * predict[:, 0] + lam * predict[:, 1]
        pick = menu_policy(score, menus)
        mean, bounds = compare(pick, ctrl, menus, source_reps)
        info.append({"lambda": float(lam), "mean": float(mean.mean()), "lower": float(bounds[:, 0].mean())})

    def best(key):
        value = max(row[key] for row in info)
        return next(row["lambda"] for row in info if row[key] >= value - TOL)

    return best("lower"), best("mean"), info


def summarize(pred, raw, labels, folds, menus):
    shape = pred["direct"].shape
    n, m, nd = shape
    lineage_ids = np.unique(folds)
    held = folds.reshape(-1)
    score = raw[held]
    t = score.mean(2)[:, menus]
    supports = technical_support(score, menus) if menus.shape[1] == 2 else None
    if supports is not None:
        cert = supports.reshape(n, m, -1)
        reversed_true = cert[:, 0] * cert[:, 1] < 0
    direct = menu_policy(pred["direct"].reshape(-1, nd), menus)
    drug_direct = drug_weights(direct, menus, nd)
    base = direct.argmax(2)
    answer = {}
    for label, values in pred.items():
        policy = menu_policy(values.reshape(-1, nd), menus)
        weight = drug_weights(policy, menus, nd)
        difference = weight - drug_direct
        regret_by_row = (t.max(2) - (t * policy).sum(2)).mean(1)
        changes = np.any(abs(policy - direct) > TOL, axis=2)
        matrix = np.stack([difference[held == v].mean(0) for v in lineage_ids])
        intervals = interval(matrix, raw[lineage_ids])
        average_gain = (matrix * raw[lineage_ids].mean(2)).sum(1)
        # Pair-by-pair changes use the technical range of the actual new and old choices.
        strictly = (policy.max(2) >= 1. - TOL) & (direct.max(2) >= 1. - TOL) & changes
        replacement = policy.argmax(2)
        selector = (np.arange(len(held))[:, None], np.arange(len(menus))[None, :])
        next_drug = menus[selector[1], replacement]
        prev_drug = menus[selector[1], base]
        lower = score.min(2)
        upper = score.max(2)
        lower_gain = lower[selector[0], next_drug] - upper[selector[0], prev_drug]
        upper_gain = upper[selector[0], next_drug] - lower[selector[0], prev_drug]
        r = {
            "regret": float(np.mean([regret_by_row[held == k].mean() for k in lineage_ids])),
            "gain_over_direct": float(average_gain.mean()),
            "technical_gain_bounds": intervals.mean(0).tolist(),
            "gain_by_lineage": dict(zip(labels, average_gain.tolist())),
            "overlapping_menu_changes": int(changes.sum()),
            "certain_helpful_changes": int(np.sum(strictly & (lower_gain > TOL))),
            "certain_harmful_changes": int(np.sum(strictly & (upper_gain < -TOL))),
        }
        if supports is not None:
            unique = policy.max(2) >= 1. - TOL
            verdict = (1 - 2 * policy.argmax(2)) * unique
            valid = verdict.reshape(n, m, -1) == cert
            r.update(strict_reversals=int(np.sum(reversed_true & valid[:, 0] & valid[:, 1])),
                     total_robust_reversal_cases=int(reversed_true.sum()),
                     unique_robust_reversal_menus=int(np.any(reversed_true, axis=0).sum()))
        answer[label] = r
    return answer


def analyse(panel, old, out):
    with np.load(panel, allow_pickle=False) as f:
        x, values, drugs, lines = (f[k] for k in ("rna", "replicates", "actions", "lineages"))
    usage, reserved, known = partition(drugs)
    known = np.asarray(known, dtype=int)
    pairs = np.array(list(combinations(reserved, 2)))
    prediction = np.load(old, allow_pickle=False)
    assert np.array_equal(prediction["held_queries"], reserved)
    assert np.array_equal(values, prediction["reps"])
    assert np.array_equal(lines, prediction["groups"])
    assert np.array_equal(prediction["shift"][:, :, 1], prediction["query_direct"][:, :, 1])
    np.testing.assert_allclose(prediction["shift_observed"], prediction["query_direct_observed"], atol=TOL)
    mean = values.mean(axis=3)
    output = {"panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest(),
              "prediction_sha256": hashlib.sha256(old.read_bytes()).hexdigest(),
              "lineages": lines.tolist(), "held_drugs": drugs[reserved].tolist(),
              "fixed_previous_menu": drugs[known].tolist(), "threshold_grid": GRID.tolist(), "scores": {}}
    folds = prediction["held"]
    cases = {}
    inner_predictions = []
    for fold in folds:
        inner = np.setdiff1d(np.arange(len(x)), fold)
        p = []
        for case in inner:
            n = inner[inner != case]
            yhat, _ = calibrate(x, mean, n, np.array([case]), usage)
            p.append({k: v[0] for k, v in yhat.items()})
        inner_predictions.append((inner, {k: np.stack([p[j][k] for j in range(len(p))]) for k in p[0]}))
    for name, stage in STAGES.items():
        output["scores"][name] = {}
        for mode, methods in MODES.items():
            direct, candidate, swap, skip = methods
            get = lambda key: prediction[key][:, :, stage, :]
            baseline, shift = get(direct), get(candidate)
            opt, opt_mean, traces = [], [], []
            for inner, p in inner_predictions:
                source_prediction = np.stack([p[direct][:, stage], p[candidate][:, stage]], axis=1)
                a, b, grid = training_gate(source_prediction, values[inner, stage], pairs)
                opt.append(a)
                opt_mean.append(b)
                traces.append(grid)
            robust = np.asarray(opt)[:, None, None]
            nominal = np.asarray(opt_mean)[:, None, None]
            pred = {
                "direct": baseline, "shift": shift, "swap": get(swap), "skip": get(skip), "common": get("common"),
                "robust_gate": baseline + robust * (shift - baseline),
                "mean_gate": baseline + nominal * (shift - baseline),
            }
            out_mode = {"robust_weights": opt, "mean_weights": opt_mean, "nested_calibration": traces}
            for tag, menus in (("binary", pairs), ("panel", reserved[None]), ("anchor", known[None])):
                out_mode[tag] = summarize(pred, values[:, stage], lines.tolist(), folds, menus)
            output["scores"][name][mode] = out_mode
            cases.update({name + "_" + mode + "_" + key: val for key, val in pred.items()})
            cases[name + "_" + mode + "_weights"] = np.array([opt, opt_mean])
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "policy.npz", **cases, held=folds, drugs=drugs, reserved=reserved, truth=values)
    (out / "scores.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    prediction.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("panel", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    analyse(a.panel, a.predictions, a.out)


if __name__ == "__main__":
    main()
