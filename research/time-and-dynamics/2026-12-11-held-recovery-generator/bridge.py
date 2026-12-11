"""Hold the entire intermediate interval out of functional branch fitting."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from rectangles import PREFIXES, SUFFIXES, read_assay


WEIGHTS = np.array([1., -1., -1., 1.])
RATES = np.array([0., .02, .05, .1, .2, .4, .8])


def fit_prefix(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def feature(first, bridge):
    age = (first + bridge - 7) / 4
    exposure = first - 2
    return np.column_stack((np.ones(len(first)), exposure, age, exposure * age))


def cut_forecast(x, y, target):
    coefficients = np.linalg.solve(x.T @ x + .01 * np.eye(x.shape[1]), x.T @ y)
    return target @ coefficients


def forecasts(s, r, train, test, truth, mid, diagnostics, state_archive):
    x, future = np.column_stack((np.ones(len(s)), s)), feature(s, r)
    record = {"zero": np.zeros_like(truth[test])}
    for mode, rates in (("constant", [0.]), ("contractive", RATES),
                        ("signed", np.r_[-RATES[1:][::-1], RATES]),
                        ("direct_affine", np.r_[-RATES[1:][::-1], RATES])):
        best = None
        anchor = float(np.min(r[train]))
        for rate in rates:
            if mode == "direct_affine":
                weights = (1 - rate * (r - anchor))[:, None]
            else:
                weights = np.exp(-rate * (r - anchor))[:, None]
            basis = x * weights
            fit = fit_prefix(basis[train], truth[train])
            loss = float(np.mean((basis[train] @ fit - truth[train]) ** 2))
            if best is None or loss < best[0] - 1e-14:
                best = (loss, rate, basis[test] @ fit, fit)
        loss, rate, expected, fit = best
        record[mode] = expected
        diagnostics[mode] = {"rate": float(rate), "train_mse": loss}
        if mode == "signed":
            # At bridge entry the anchored coefficients equal exp(rate*anchor)*fit.
            state0 = x[test] * np.exp(rate * anchor)
            half = np.exp(-rate * r[test, None] / 2)
            saved = state0 * half
            continued = (saved * half) @ fit
            diagnostics["signed"]["replay_max"] = float(np.max(abs(continued - expected)))
            state_archive.update({"first_A": (saved / 2).tolist(), "first_B": (-saved / 2).tolist(),
                                  "duration_remaining": (r[test] / 2).tolist(),
                                  "rate": float(rate), "readout": fit.tolist()})
            state_swap = (-saved * half) @ fit
            record["signed_swap"] = state_swap
            np.testing.assert_allclose(continued, expected, atol=1e-9, rtol=1e-12)
    record["direct_age_ridge"] = cut_forecast(future[train], truth[train], future[test])
    if mid is not None:
        cut_regression = fit_prefix(mid[train, None], truth[train])
        estimated_cut = cut_forecast(future[train], mid[train], future[test])
        record["predicted_ctg"] = estimated_cut[:, None] @ cut_regression
        record["measured_ctg"] = mid[test, None] @ cut_regression
        record["measured_ctg_swap"] = -record["measured_ctg"]
    return record


def structural(values, limits, s, r):
    held = {}
    outside_rank_one = {}
    for exposure in np.unique(s):
        held[int(exposure)] = {int(length): float(np.sqrt(np.mean(values[(s == exposure) & (r == length)] ** 2)))
                               for length in np.unique(r)}
        energy = np.linalg.svd(values[s == exposure], compute_uv=False) ** 2
        outside_rank_one[int(exposure)] = float(energy[1:].sum() / energy.sum())
    hits = []
    for exposure in np.unique(s):
        for a, b in combinations(np.unique(r), 2):
            lo, hi = limits[(s == exposure) & (r == a)][0].T
            later_lo, later_hi = limits[(s == exposure) & (r == b)][0].T
            reverse = ((lo > 0) & (later_hi < 0)) | ((hi < 0) & (later_lo > 0))
            for j in np.flatnonzero(reverse):
                hits.append([int(exposure), int(a), int(b), int(j)])
    return {"rms_by_first_and_bridge": held, "opposite_technical_signs": hits,
            "energy_outside_rank_one_by_first": outside_rank_one}


def run(workbook, out):
    mid, observed = read_assay(workbook)
    s, r = np.asarray(PREFIXES).T
    rows = []
    details = []
    structure = {}
    for panel, factor in product(("no_final_recovery", "all_recovery"), ("normalized", "raw", "log")):
        horizon = [tag for tag in SUFFIXES if panel == "all_recovery" or tag[1] == 0]
        if factor == "log":
            horizon = [post for post in horizon if all(np.nanmin(observed[pre+post][0]) > 0 for pre in PREFIXES)]
        values = np.empty((len(s), len(horizon)))
        intervals = np.empty((*values.shape, 2))
        for i, pre in enumerate(PREFIXES):
            for j, post in enumerate(horizon):
                well, vehicle = observed[pre + post]
                denominator = vehicle if factor == "normalized" else 1
                lows, highs = np.nanmin(well, axis=1), np.nanmax(well, axis=1)
                means = np.nanmean(well, axis=1)
                if factor == "log":
                    lows, highs, means = np.log(lows), np.log(highs), np.log(means)
                signed_lows = np.where(WEIGHTS > 0, lows, -highs)
                signed_highs = np.where(WEIGHTS > 0, highs, -lows)
                values[i, j] = WEIGHTS @ means / denominator
                intervals[i, j] = np.array([signed_lows.sum(), signed_highs.sum()]) / denominator
        truth = values
        # Only the normalized early values are available through the archived assay reader.
        cut = np.array([mid[p][0] - mid[p][1] for p in PREFIXES]) if factor == "normalized" else None
        context = panel + "_" + factor
        structure[context] = structural(truth, intervals, s, r)
        structure[context]["last_clocks"] = horizon
        for bridge, exposure in product(np.unique(r), (0, 1, 2, 3)):
            train = (r != bridge) & (s != exposure)
            test = (r == bridge) & ((s == exposure) | (exposure == 0))
            diagnostic = {}
            state_archive = {}
            fit = forecasts(s, r, train, test, truth, cut, diagnostic, state_archive)
            details.append({"panel_scale": context, "bridge": int(bridge), "held_first": exposure,
                            "first_exposures": s[test].tolist(), "last_clocks": horizon,
                            "truth": truth[test].tolist(), "signed_flow": state_archive,
                            "models": {k: v.tolist() for k, v in fit.items()}})
            for label, estimate in fit.items():
                error = estimate - truth[test]
                rows.append({"panel_scale": context, "bridge": int(bridge), "held_first": exposure,
                             "model": label, "n": error.size, "mse": float(np.mean(error ** 2)),
                             "direction": float(np.mean(np.sign(estimate) == np.sign(truth[test]))),
                             "fit": diagnostic.get(label, {})})
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("scores", {"structure": structure, "folds": rows}), ("predictions", details)):
        (out / (name + ".json")).write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workbook", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.workbook, args.out)
