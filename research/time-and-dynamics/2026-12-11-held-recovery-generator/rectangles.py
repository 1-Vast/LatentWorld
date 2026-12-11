"""Read the published assay and check scalar order-preservation invariants."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import minimize_scalar

from sheets import rows


PREFIXES = tuple(product([1, 2, 3], [2, 5, 10]))
SUFFIXES = tuple(product([1, 2, 3], [0, 2, 5, 10]))
# The source orders vehicle, AA, BB, AB, BA. Align the four arms as AA, AB, BA, BB.
ARM_INDICES = [1, 3, 4, 2]


def read_assay(workbook):
    mid = {}
    end = {}
    for row in rows(workbook):
        if len(row) < 16 or not row[0]:
            continue
        times = tuple(map(int, re.findall(r"(\d+)\s*d\s*[TR]", str(row[0]))))
        if len(times) < 2:
            continue
        data = np.array([np.nan if isinstance(value, str) and "*" in value else float(value)
                         for value in row[1:16]]).reshape(5, 3)
        if np.min(np.isfinite(data).sum(1)) < 2 or np.any(~np.isfinite(data[0])):
            raise ValueError(f"Insufficient readings for {row[0]}")
        denominator = float(data[0].mean())
        if denominator <= 0:
            raise ValueError("Vehicle signal must be positive")
        values = data[ARM_INDICES]
        if len(times) == 2:
            if times in mid or not np.array_equal(values[[0, 2]], values[[1, 3]], equal_nan=True):
                raise ValueError(f"Unexpected prefix bookkeeping for {row[0]}")
            mid[times] = np.nanmean(values[[0, 2]], axis=1) / denominator - 1
        else:
            key = times if len(times) == 4 else (*times, 0)
            if key in end:
                raise ValueError(f"Duplicate endpoint row {row[0]}")
            end[key] = values, denominator
    if set(mid) != set(PREFIXES) or set(end) != {p + q for p, q in product(PREFIXES, SUFFIXES)}:
        raise ValueError("Source coverage differs from the registered rectangle")
    return mid, end


def contrasts(values):
    means = np.nanmean(values, axis=1)
    alt = np.nanmin(values, axis=1), np.nanmax(values, axis=1)
    lo, hi = alt
    return means[:2] - means[2:], np.column_stack((lo[:2] - hi[2:], hi[:2] - lo[2:]))


def sign_certified(interval):
    return int(interval[0] > 0) - int(interval[1] < 0)


def rank_profile(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    energy = singular ** 2
    return {"singular_values": singular.tolist(),
            "energy_outside_rank": {str(rank): float(energy[rank:].sum() / energy.sum())
                                    for rank in (1, 2, 3)}}


def paired_residual(contrasts, duration, rate):
    gain = np.exp(rate * duration)
    return (contrasts[:, 0] - gain * contrasts[:, 1]) / np.hypot(1.0, gain)


def analyse(end):
    keys = list(end)
    table = np.array(keys)
    normalized = {}
    raw = {}
    intervals = {}
    for key, (values, denominator) in end.items():
        delta, interval = contrasts(values)
        raw[key] = delta
        normalized[key] = delta / denominator
        intervals[key] = interval / denominator
    conflicts = []
    for key in keys:
        if np.prod([sign_certified(i) for i in intervals[key]]) < 0:
            conflicts.append({"schedule": key, "observed": normalized[key].tolist(),
                              "technical_ranges": intervals[key].tolist()})
    recovery_conflicts = []
    for prefix, duration, arm in product(PREFIXES, (1, 2, 3), (0, 1)):
        for a, b in combinations((0, 2, 5, 10), 2):
            first = intervals[(*prefix, duration, a)][arm]
            second = intervals[(*prefix, duration, b)][arm]
            if sign_certified(first) * sign_certified(second) < 0:
                recovery_conflicts.append({"history_clock": prefix, "active_suffix_days": duration,
                                          "action": "AB"[arm], "recovery_days": [a, b],
                                          "technical_ranges": [first.tolist(), second.tolist()]})
    scores = []
    d = np.stack([normalized[key] for key in keys])
    for prefix, recovery in product(PREFIXES, (0, 2, 5, 10)):
        same_prefix = (table[:, :2] == prefix).all(1)
        train = ~same_prefix & (table[:, 3] != recovery)
        test = same_prefix & (table[:, 3] == recovery)
        fit = minimize_scalar(lambda rate: np.mean(paired_residual(d[train], table[train, 2], rate) ** 2),
                              bounds=(-2, 2), method="bounded")
        scores.append({"prefix": prefix, "recovery": recovery, "rate": float(fit.x),
                       "fitted_rate_mse": float(np.mean(paired_residual(d[test], table[test, 2], fit.x) ** 2)),
                       "equal_rate_mse": float(np.mean(paired_residual(d[test], table[test, 2], 0) ** 2))})
    return {"n_rectangles": len(end),
            "opposite_mean_signs": int(sum(np.prod(v) < 0 for v in normalized.values())),
            "within_rectangle_technical_conflicts": conflicts,
            "same_action_recovery_technical_conflicts": recovery_conflicts,
            "rank": {name: rank_profile(np.stack([np.concatenate([data[p+q] for q in SUFFIXES])
                                                  for p in PREFIXES]))
                     for name, data in (("raw", raw), ("normalized", normalized))},
            "paired_proportionality": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _, end = read_assay(args.workbook)
    args.output.write_text(json.dumps(analyse(end), indent=2) + "\n", encoding="utf-8")
