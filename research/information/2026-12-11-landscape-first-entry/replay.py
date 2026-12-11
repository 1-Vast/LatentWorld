"""Replay marked forecasts and quantify what is lost when track IDs are removed."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


HORIZONS = (2, 4, 8)
STATES = ("level", "momentum", "root", "neutral")


def forward(mass, kernel, region):
    # Column-vector version with an explicit absorbing flag.
    transition = np.zeros((len(region) + 1, len(region) + 1))
    transition[:-1, :-1] = kernel.T
    transition[-1, :-1] = kernel[:, region].sum(axis=1)
    transition[np.flatnonzero(region)] = 0
    transition[-1, -1] = 1
    state = np.vstack([mass.T, np.zeros(len(mass))])
    return np.column_stack([(np.linalg.matrix_power(transition, h) @ state)[-1]
                            for h in range(1, 9)])


def bounds(margins):
    # Categories are unresolved region, bottom region A, and top region B.
    a, b = margins[:, 1], margins[:, 2]
    prev_a = np.r_[0.0, np.cumsum(a)[:-1]]
    prev_b = np.r_[0.0, np.cumsum(b)[:-1]]
    return np.maximum(0, (b - prev_a).max()), min(1, b.sum(), (1 - a + prev_b).min())


def lp_bounds(margins):
    n = len(margins)
    arc = np.arange(n * 9).reshape(n, 3, 3)
    matrix = np.zeros((6 * n, n * 9))
    rhs = np.zeros(6 * n)
    objective = np.zeros(n * 9)
    rhs[0] = 1
    for t in range(n):
        for status in range(3):
            matrix[6 * t + status, arc[t, status]] = 1
            for region in range(3):
                idx = arc[t, status, region]
                next_status = status or region
                matrix[6 * t + 3 + region, idx] = 1
                if t + 1 < n:
                    matrix[6 * (t + 1) + next_status, idx] = -1
                else:
                    objective[idx] = next_status == 2
        rhs[6 * t + 3:6 * t + 6] = margins[t]
    minimum = linprog(objective, A_eq=matrix, b_eq=rhs, method="highs")
    maximum = linprog(-objective, A_eq=matrix, b_eq=rhs, method="highs")
    assert minimum.success and maximum.success
    return minimum.fun, -maximum.fun


def competing(entries, low, high, well, arm):
    regions = np.where(entries <= low, 1, np.where(entries > high, 2, 0))
    ans = {}
    largest_error = 0
    for actions in (0, 1):
        wells = []
        ids = np.unique(well[arm == actions])
        for w in ids:
            fragment = regions[(arm == actions) & (well == w)]
            if not len(fragment):
                continue
            hist = np.eye(3)[fragment].mean(axis=0)
            row = np.arange(len(fragment))
            stats = []
            for h in HORIZONS:
                sequence = np.column_stack([fragment[:, :h], np.zeros(len(fragment), dtype=int)])
                first = np.argmax(np.column_stack([fragment[:, :h] != 0, np.ones(len(fragment), dtype=bool)]), axis=1)
                value = (sequence[row, first] == 2).mean()
                lower, upper = bounds(hist[:h])
                check = lp_bounds(hist[:h])
                largest_error = max(largest_error, abs(lower - check[0]), abs(upper - check[1]))
                assert lower <= value + 1e-10 and value <= upper + 1e-10
                stats.append([value, lower, upper, hist[h - 1, 2]])
            wells.append(stats)
        assert len(wells) == len(ids)
        ans[str(actions)] = {"cells": int((arm == actions).sum()), "wells": len(wells),
                             "points": np.mean(wells, axis=0).tolist()}
    a, b = np.asarray(ans["0"]["points"]), np.asarray(ans["1"]["points"])
    return {"arms": ans, "difference": np.column_stack([b[:, 0] - a[:, 0], b[:, 1] - a[:, 2],
                                                         b[:, 2] - a[:, 1]]).tolist()}, largest_error


def replay(path, panel, day, fold):
    f = np.load(path, allow_pickle=False)
    rows = f["row"]
    index = {row: k for k, row in enumerate(panel["source_row"])}
    ids = np.array([index[row] for row in rows])
    assert np.all(panel["plate"][ids].astype(int) == day)
    assert np.array_equal(panel["well"][ids].astype(int), f["well"])
    assert np.array_equal((panel["arm"][ids] == "inhibit").astype(int), f["arm"])
    report = panel["y"][ids, 149:189].reshape(-1, 8, 5).mean(axis=2)
    region = report > float(f["threshold"])
    assert np.array_equal(report, f["reporter_grid"])
    assert np.array_equal(region, f["occupancy"])
    assert np.array_equal(np.logical_or.accumulate(region, axis=1), f["hit"])
    max_error = 0.0
    count = 0
    skip = {}

    def wellmean(x, arm=None):
        ok = np.ones(len(rows), dtype=bool) if arm is None else (f["arm"] == arm)
        return np.mean([x[ok & (f["well"] == w)].mean(axis=0) for w in np.unique(f["well"][ok])], axis=0)

    score = np.asarray(HORIZONS) - 1
    for name in STATES:
        kernels = f[f"{name}_kernels"]
        high = f[f"{name}_region"]
        assert np.min(kernels) > 0 and np.allclose(kernels.sum(axis=2), 1)
        early = f[f"{name}_early"]
        state = early
        for _ in range(4):
            state = state @ kernels[0]
        assert np.allclose(state, f[f"open_{name}_mass"], atol=1e-14, rtol=0)
        for mode in ("open", "updated"):
            variants = ("", "_swap") if name != "level" else ("",)
            for variant in variants:
                model = f"{mode}_{name}{variant}"
                initial = f[f"{model}_mass"]
                if variant:
                    full = f[f"{mode}_{name}_mass"]
                    shape = (len(full), -1, 2)
                    assert np.allclose(full.reshape(shape).sum(2), initial.reshape(shape).sum(2))
                prediction = np.stack([forward(initial, kernel, high) for kernel in kernels], axis=1)
                brier = wellmean((prediction[np.arange(len(rows)), f["arm"]] - f["hit"]) ** 2)
                diff = wellmean(prediction[:, 1] - prediction[:, 0])
                max_error = max(max_error, np.max(np.abs(prediction - f[model])),
                                np.max(np.abs(brier[score] - fold["scores"][model]["brier"])),
                                np.max(np.abs(diff[score] - fold["scores"][model]["predicted_difference"])))
                count += int(prediction.size + 2 * len(HORIZONS))
        persistence = np.stack([forward(early, kernel, high) for kernel in kernels], axis=1)
        factual = persistence[np.arange(len(rows)), f["arm"]]
        skip[name] = {"brier": wellmean((factual - f["hit"]) ** 2)[score].tolist(),
                      "predicted_difference": wellmean(persistence[:, 1] - persistence[:, 0])[score].tolist()}
    low = f["edges"][1]
    current = panel["y"][ids, 144:149].mean(axis=1)
    below = current <= float(f["threshold"])
    below_scores = {}
    actual = f["hit"]
    treated = f["arm"]
    wells = f["well"]

    def below_mean(values, arm=None):
        subset = below if arm is None else (below & (treated == arm))
        return np.mean([values[subset & (wells == w)].mean(axis=0)
                        for w in np.unique(wells[subset])], axis=0)

    real_difference = below_mean(actual, 1) - below_mean(actual, 0)
    for model in ("open_level", "open_root", "open_neutral", "open_direct",
                  "updated_level", "updated_root", "updated_neutral", "updated_direct"):
        prediction = f[model]
        factual = prediction[np.arange(len(rows)), treated]
        below_scores[model] = {
            "brier": below_mean((factual - actual) ** 2)[score].tolist(),
            "predicted_difference": below_mean(prediction[:, 1] - prediction[:, 0])[score].tolist(),
            "real_difference": real_difference[score].tolist(),
        }
    neutral = (current > low) & (current <= float(f["threshold"]))
    audit, bounds_error = competing(report[neutral], low, float(f["threshold"]), f["well"][neutral], f["arm"][neutral])
    assert max_error < 2e-12 and bounds_error < 2e-10
    return {"numeric_checks": count, "maximum_absolute_error": float(max_error),
            "skip_prefix": skip, "retrospective_below_cut": below_scores, "competing_events": audit,
            "competing_bounds_lp_error": float(bounds_error)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    scores = json.loads((args.run / "scores.json").read_text(encoding="utf-8"))
    assert scores["threshold_quantile"] == .75
    report = {}
    for dose in (1, 10):
        file = args.panel / f"dose{dose}.npz"
        assert hashlib.sha256(file.read_bytes()).hexdigest() == scores["inputs"][str(dose)]
        with np.load(file, allow_pickle=False) as panel:
            for day in (1, 2, 3):
                label = f"{dose}_{day}"
                report[label] = replay(args.run / f"dose{dose}_day{day}.npz", panel, day, scores["folds"][label])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
