"""Independent structural and decision checks using archived source wells."""

import argparse
from decimal import Decimal
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

from alignment import FLOOR, expand, raw_data, raw_units
from rectangles import PREFIXES, read_assay


def determinant(matrix):
    n = len(matrix)
    total = Decimal(0)
    for order in permutations(range(n)):
        minus = sum(order[i] > order[j] for i in range(n) for j in range(i + 1, n)) % 2
        part = Decimal(1)
        for i, j in enumerate(order):
            part *= matrix[i][j]
        total += (-part if minus else part)
    return total


def rank_corners(raw, witness):
    prefix, suffix = witness["prefixes"], witness["suffixes"]
    lower, upper = [], []
    for p, q in product(prefix, suffix):
        values = raw[tuple(p + q)][0]
        lo, hi = [list(map(lambda x: Decimal(str(x)), f(values, axis=1)))
                  for f in (np.nanmin, np.nanmax)]
        lower.append((lo[0] - hi[1] - hi[2] + lo[3]) / Decimal(10_000))
        upper.append((hi[0] - lo[1] - lo[2] + hi[3]) / Decimal(10_000))
    verified = []
    for s in product((0, 1), repeat=9):
        v = [hi if b else lo for b, lo, hi in zip(s, lower, upper)]
        verified.append(determinant([v[0:3], v[3:6], v[6:9]]))
    interval = [float(min(verified)), float(max(verified))]
    assert min(verified) * max(verified) > 0
    assert np.max(abs(np.array(interval) - witness["determinant"])) < 1e-12
    return {"corners": len(verified), "determinant_decimal": [str(min(verified)), str(max(verified))]}


def feasible(base, slope, lo, hi, reference):
    low, high = np.full(len(base), np.inf), np.full(len(base), -np.inf)
    useful = abs(slope) > 1e-14
    possible = (hi >= 0) & useful
    clipped_min = np.maximum(0, lo)
    ylo = np.log((clipped_min + FLOOR) / (reference + FLOOR))
    ylo[lo <= 0] = -np.inf
    yhi = np.log((np.maximum(0, hi) + FLOOR) / (reference + FLOOR))
    x = (ylo[possible] - base[possible]) / slope[possible]
    y = (yhi[possible] - base[possible]) / slope[possible]
    low[possible] = np.maximum(-1, np.minimum(x, y))
    high[possible] = np.minimum(1, np.maximum(x, y))
    no_effect = (~useful) & (raw_units(base, reference) >= lo) & (raw_units(base, reference) <= hi)
    low[no_effect], high[no_effect] = -1, 1
    valid = low <= high
    endpoints = np.unique(np.r_[low[valid], high[valid], 0.])
    coverage = np.count_nonzero((low[:, None] <= endpoints) & (endpoints <= high[:, None]), axis=0)
    return {"any_alignment_supported": int(valid.sum()), "best_common_alignment_supports": int(coverage.max()),
            "total": len(base)}


def weights(prediction):
    paired = prediction.reshape(-1, 2)
    choices = (paired == paired.min(axis=1)[:, None]).astype(float)
    choices[abs(paired[:, 0] - paired[:, 1]) <= 1e-12] = 1
    return (choices / choices.sum(axis=1, keepdims=True)).ravel()


def revisit(book, run, scale):
    reference, early, raw, vehicle = raw_data(book, scale)
    p = np.load(run / "predictions.npz")
    routes, target, wells = p["routes"], p["target"], p["well"]
    scores = json.loads((run / "scores.json").read_text())
    t, r, _, _, a, b = routes.T
    raw = raw.reshape(-1, 3)
    bounds = np.repeat(vehicle, 4)
    reference_w = weights(p["same_suffix_reference"])
    minimum, maximum = np.nanmin(wells, axis=1), np.nanmax(wells, axis=1)
    verification = 0.
    replayed = 0
    coverage = {}
    regret = {}
    for active, rest in PREFIXES:
        selection = (t == active) & (r == rest)
        key = f"days{active}_gap{rest}"
        frame = np.load(run / f"{key}.npz")
        assert np.array_equal(frame["route"], routes[selection])
        targets = frame["route"].T
        for mode, rho in (("neutral", 0), ("aligned", 1), ("opposed", -1)):
            log_y = expand(*targets, frame["params"], rho)
            expected = raw_units(log_y, reference) / bounds[selection]
            verification = max(verification, np.max(abs(expected - p[mode][selection])))
            replayed += len(log_y)
        for arm in ("AB", "BA", "both"):
            rho = scores["folds"][key]["alignment"][arm]["rho"]
            log_y = expand(*targets, frame["params"], rho)
            expected = raw_units(log_y, reference) / bounds[selection]
            verification = max(verification, np.max(abs(expected - p[f"align_{arm}"][selection])))
            cut = np.log(np.array([early[x, y][z] + FLOOR for x, y, _, _, z, _ in routes[selection]])
                         / (reference + FLOOR))
            expected_observed = raw_units(expand(*targets, frame["params"], rho, cut=cut), reference) / bounds[selection]
            verification = max(verification, np.max(abs(expected_observed - p[f"align_{arm}_observe"][selection])))
            replayed += 2 * len(log_y)
        switches = a[selection] != b[selection]
        selected = raw[selection][switches]
        coverage[key] = feasible(frame["log_base"][switches], frame["log_slope"][switches],
                                 np.nanmin(selected, axis=1), np.nanmax(selected, axis=1), reference)
    for key in scores["scores"]:
        coeff = reference_w - weights(p[key])
        lo = np.minimum(coeff * minimum, coeff * maximum)
        hi = np.maximum(coeff * minimum, coeff * maximum)
        observed = target.reshape(-1, 2)
        val = np.mean((weights(p[key]).reshape(-1, 2) * observed).sum(axis=1) - observed.min(axis=1))
        assert abs(val - scores["scores"][key]["action_regret"]) < 1e-12
        regret[key] = [float(lo.sum() / len(observed)), float(hi.sum() / len(observed))]
    reciprocal = {}
    for name, selection in (("calibrated_AB_predict_BA", a > b), ("calibrated_BA_predict_AB", a < b)):
        key = "AB" if "predict_BA" in name else "BA"
        reciprocal[name] = {model: float(np.sqrt(np.mean((p[model][selection] - target[selection]) ** 2)))
                            for model in ("neutral", "same_suffix_reference", f"align_{key}", f"direct_{key}")}
    assert verification < 1e-10 and len(routes) == 432
    return {"maximum_replay_error": float(verification), "replayed_endpoints": replayed, "range_by_fold": coverage,
            "gain_vs_same_suffix_reference": regret, "reciprocal_rmse": reciprocal}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("rank_json", type=Path)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("vehicle_dir", type=Path)
    args = parser.parse_args()
    rank = json.loads(args.rank_json.read_text())
    _, raw = read_assay(args.workbook)
    section = rank["raw_per_10000"]
    strongest = section["subsets"]["all"]["3"]["strongest"][0]
    fixed = section["fixed_clock"]["second_dose_duration"]["3"]["strongest"][0]
    assert all(x[0] == 3 for x in fixed["prefixes"] + fixed["suffixes"])
    result = {"rank": {"strongest": rank_corners(raw, strongest), "both_exposures_three_days": rank_corners(raw, fixed)},
              "raw": revisit(args.workbook, args.raw_dir, "raw"),
              "vehicle": revisit(args.workbook, args.vehicle_dir, "vehicle")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
