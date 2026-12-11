"""Recompute empirical decision values and technical extrema from saved policies."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from shift import calibrate


def compare(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


def dated(a):
    return json.loads((a / "scores.json").read_text())


def best(values):
    s = values >= values.max() - 1e-12
    return s / s.sum()


def explicit_policy(values, masks):
    answer = np.zeros((len(values), values.shape[1]))
    for i, row in enumerate(values):
        for m in masks:
            answer[i, m] += best(row[m]) / len(masks)
    return answer


def decision_policy(path, source):
    save = np.load(path / "policy.npz", allow_pickle=False)
    r = dated(path)
    folds = save["held"]
    line = folds.ravel()
    hold = save["reserved"]
    anchor = np.array([np.flatnonzero(save["drugs"] == d)[0] for d in r["fixed_previous_menu"]])
    y = save["truth"]
    packs = {"binary": np.array(list(combinations(hold, 2))), "panel": hold[None], "anchor": anchor[None]}
    errors, total = [], 0
    for naming, stage in (("VDC3", 1), ("EC3", 2)):
        for mode, v in r["scores"][naming].items():
            label = naming + "_" + mode + "_"
            theta = save[label + "weights"]
            errors.append(compare(theta, [v["robust_weights"], v["mean_weights"]]))
            for i, table in enumerate(v["nested_calibration"]):
                for method, metric in enumerate(("lower", "mean")):
                    top = max(j[metric] for j in table)
                    first = [j["lambda"] for j in table if j[metric] >= top-1e-12][0]
                    errors.append(compare(first, theta[method][i]))
            for menu, pairs in packs.items():
                direct = explicit_policy(save[label + "direct"].reshape(-1, 48), pairs)
                for method, q in v[menu].items():
                    pred = save[label + method].reshape(-1, 48)
                    weights = explicit_policy(pred, pairs)
                    # Move all repetitions onto one observed lineage/drug row.
                    coefficients = np.zeros((len(y), 48))
                    np.add.at(coefficients, line, weights - direct)
                    coefficients /= np.bincount(line)[:, None] * len(y)
                    read = y[:, stage]
                    # Independently select the worst/best observed number for each coefficient.
                    tech = (coefficients[:, :, None] * read)
                    full = (tech.min(2).sum(), tech.max(2).sum())
                    errors.append(compare(full, q["technical_gain_bounds"]))
                    errors.append(compare(tech.mean(axis=2).sum(), q["gain_over_direct"]))
                    total += 3
    with np.load(source, allow_pickle=False) as raw:
        x, y = raw["rna"], raw["replicates"].mean(axis=3)
    ids = np.arange(len(x))
    use = np.setdiff1d(np.arange(y.shape[-1]), hold)
    outside = folds[0]
    inner = np.setdiff1d(ids, outside)
    changed = y.copy()
    changed[outside] += np.random.default_rng(145).normal(0, 100, y[outside].shape)
    for j in inner:
        train = np.setdiff1d(inner, [j])
        original, _ = calibrate(x, y, train, np.array([j]), use)
        after, _ = calibrate(x, changed, train, np.array([j]), use)
        for k in original:
            np.testing.assert_array_equal(original[k], after[k])
            total += np.size(original[k])
    return max(errors), total


def finite_ctg(path):
    with np.load(path / "ctg_models.npz", allow_pickle=False) as f:
        target = f["technical"]
        r = dated(path)
        error = []
        n = 0
        for mode, options in (("open", ("direct_floor", "exchange2")),
                              ("observed", ("direct_observed_floor", "exchange2_observed"))):
            start, new = options
            for row in r["scores"][mode]["fixed_mixture_curve"]:
                w = row["flow_weight"]
                first = f[start]
                second = (1 - w) * f[start] + w * f[new]
                lows, highs = [], []
                for a, b, y in zip(first, second, target):
                    d = best(b) - best(a)
                    joint = [p @ d for p in map(np.array, product(*(x[np.isfinite(x)] for x in y)))]
                    lows.append(min(joint))
                    highs.append(max(joint))
                    n += len(joint)
                error.append(compare([np.mean(lows), np.mean(highs)], row["technical_gain_bounds"]))
    return max(error), n


def submenu(path, sample):
    raw = np.load(sample, allow_pickle=False)
    ids = raw["ids"]
    utility = raw["rep"].mean(2)
    d = dated(path)
    deviations = []
    for k, score in d["scores"].items():
        with np.load(path / f"menu_{k}.npz", allow_pickle=False) as f:
            p = f["probabilities"]
            test = f["test_rows"]
            best_exp = np.sum(f["oracle"] * utility[test], axis=1)
            for i, m in enumerate(d["methods"]):
                cost = best_exp - np.sum(p[i] * utility[test], axis=1)
                by_line = []
                for line in np.unique(ids[test]):
                    rr = np.unique(test[ids[test] == line])
                    by_line.append(np.mean([cost[test == r].mean() for r in rr]))
                deviations.append(compare(np.mean(by_line), score[m]["mean_regret"]))
    raw.close()
    return max(deviations), len(deviations)


def allocation(path, sample):
    with np.load(sample, allow_pickle=False) as f:
        means = f["rep"].mean(2)
        lo, hi = f["rep"].min(2), f["rep"].max(2)
    d = dated(path)
    with np.load(path / "assignments.npz", allow_pickle=False) as a:
        i, j, x, y = a["cells"].T
        s = a["signs"]
        weights = a["weights"]
        p, q = means[i, x] + means[j, y], means[i, y] + means[j, x]
        val = np.maximum(p, q)
        assigned = np.where(s > 0, p[:, None], np.where(s < 0, q[:, None], (p + q)[:, None] / 2))
        loss = np.einsum("n,nk->k", weights, val[:, None] - assigned) / 2.
        error = []
        for k, name in enumerate(a["methods"]):
            error.append(compare(loss[k], d["methods"][name]["regret"]))
            ref = list(a["methods"]).index("direct_full")
            coeff = a["coefficient"][k] - a["coefficient"][ref]
            projected = coeff * np.where(coeff >= 0, lo, hi), coeff * np.where(coeff >= 0, hi, lo)
            error.append(compare([x.sum() for x in projected], d["methods"][name]["technical_gain_bounds"]))
    return max(error), len(i) * len(d["methods"])


def dose_alignment(older, audited):
    stage_codes = {"vdc1": 0, "ec2": 3, "vdc3": 4, "ec3": 5, "vdc4": 6, "ec4": 7, "vdc5": 8, "ec5": 9}
    with np.load(older, allow_pickle=False) as o, np.load(audited, allow_pickle=False) as a:
        coordinates = {(stage, source): i for i, (stage, source) in enumerate(zip(a["phase"], a["lineage"]))}
        order = [coordinates[stage_codes[s], int(k)] for s, k in zip(o["stage"], o["ids"])]
        drugs = {v: k for k, v in enumerate(a["action_id"])}
        d = [drugs[u] for u in o["actions"]]
        validation = -a["replicates"][order][:, d]
        error = compare(o["rep"], validation)
        assert error == 0 and len(a["action_concentration"]) == len(drugs)
        return error, validation.size


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("older_source", type=Path)
    p.add_argument("audited_panel", type=Path)
    a = p.parse_args()
    scores = {
        "nested_policy": decision_policy(a.runs / "main", a.source),
        "ctg_well_combinations": finite_ctg(a.runs / "ctg"),
        "uniform_submenus": submenu(a.runs / "submenus", a.older_source),
        "matched_assignments": allocation(a.runs / "allocation", a.older_source),
        "screen_value_and_dose_alignment": dose_alignment(a.older_source, a.audited_panel),
    }
    assert max(v[0] for v in scores.values()) < 2e-12
    print(json.dumps({k: {"maximum_error": e, "checks": n} for k, (e, n) in scores.items()}, indent=2))


if __name__ == "__main__":
    main()
