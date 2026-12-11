"""Functionally score the exact held recovery schedules on their measured wells."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rectangles import PREFIXES, read_assay


GRID = np.linspace(0, 1, 9)
TOL = 1e-12
NAMES = (
    "direct", "direct_floor", "direct_observed_floor", "mass1", "diagonal2",
    "exchange2", "exchange2_swap_composition", "exchange2_observed", "age2",
)


def choice(score):
    best = np.max(score, axis=-1, keepdims=True)
    p = 1. * ((best - score) <= TOL)
    return p / np.sum(p, axis=1, keepdims=True)


def bounds(g, low, high):
    a, b = g * low, g * high
    return np.minimum(a, b).sum(1), np.maximum(a, b).sum(1)


def assess(weights, base, truth, ident, stable, groups):
    y = np.nanmean(truth, axis=2)
    lo = np.nanmin(truth, axis=2)
    hi = np.nanmax(truth, axis=2)
    w = weights - base
    a, b = bounds(w, lo, hi)
    different = np.max(abs(w), axis=1) > TOL
    reg = y.max(1) - (weights * y).sum(1)
    mean_gain = (w * y).sum(1)
    direction = (weights[:, 0] > 1 - TOL).astype(int) - (weights[:, 1] > 1 - TOL).astype(int)
    resolved = direction == stable
    reversal = stable.reshape(-1, 2).prod(1) < 0
    both = resolved.reshape(-1, 2).all(1) & reversal
    return {
        "regret": float(reg.mean()),
        "gain": float(mean_gain.mean()),
        "technical_gain_bounds": [float(z.mean()) for z in (a, b)],
        "changed_contexts": int(different.sum()),
        "certain_positive_changes": int((different & (a > TOL)).sum()),
        "certain_negative_changes": int((different & (b < -TOL)).sum()),
        "strict_reversal_success": int(both.sum()), "strict_reversal_support": int(reversal.sum()),
        "gain_by_final_recovery": {str(r): float(mean_gain[ident[:, 3] == r].mean()) for r in groups},
    }


def load(inputs, assay):
    raw = []
    menu_codes = []
    pred = {k: [] for k in NAMES}
    for f in sorted(inputs.glob("fold_*.npz")):
        with np.load(f, allow_pickle=False) as a:
            for point in range(0, len(a["routes"]), 2):
                origin, seg2, recovery, _ = a["routes"][point]
                other = a["routes"][point + 1]
                assert np.array_equal(a["routes"][point, :3], other[:3])
                assert tuple(a["routes"][point:point + 2, 3]) == (0, 1)
                first = PREFIXES[origin // 2]
                y, vehicle = assay[(*first, seg2, recovery)]
                outcome = 1 - y[2 * (origin % 2):2 * (origin % 2) + 2] / vehicle
                assert np.allclose(np.nanmean(outcome, axis=1), -a["target"][point:point + 2], atol=2e-14, rtol=0)
                codes = (*first, seg2, recovery, origin % 2)
                raw.append(outcome)
                menu_codes.append(codes)
                for name in pred:
                    pred[name].append(-a[name][0, point:point + 2])
    order = sorted(range(len(menu_codes)), key=menu_codes.__getitem__)
    labels = np.array(menu_codes)[order]
    assert len(labels) == len(np.unique(labels, axis=0)) == 216
    assert np.array_equal(labels[::2, :-1], labels[1::2, :-1])
    return labels, np.array(raw)[order], {k: np.array(x)[order] for k, x in pred.items()}


def calibrations(score, raw, code, stable):
    y = np.nanmean(raw, axis=2)
    lo = np.nanmin(raw, axis=2)
    hi = np.nanmax(raw, axis=2)
    groups = np.unique(code[:, 3])
    result = {}
    for label, names in {
        "open": ("direct_floor", "exchange2", "exchange2_swap_composition"),
        "observed": ("direct_observed_floor", "exchange2_observed"),
    }.items():
        base, shift = names[:2]
        ref = choice(score[base])
        alternative = choice(score[shift])
        weights = {k: choice(score[k]) for k in names}
        ms = {k: assess(p, ref, raw, code, stable, groups) for k, p in weights.items()}
        ms["fixed_mixture_curve"] = []
        for alpha in GRID:
            z = choice(score[base] + alpha * (score[shift] - score[base]))
            ms["fixed_mixture_curve"].append({"flow_weight": float(alpha),
                                               **assess(z, ref, raw, code, stable, groups)})
        # Retrospective ceiling for choosing only between the two fixed model policies.
        g = alternative - ref
        gains = np.sum(g * y, axis=1)
        lower, upper = bounds(g, lo, hi)
        ms["retrospective_positive_gain_mean"] = float(np.maximum(gains, 0).mean())
        ms["retrospective_certified_gain"] = float(np.maximum(lower, 0).mean())
        ms["retrospective_optimistic_gain"] = float(np.maximum(upper, 0).mean())
        result[label] = ms
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("assay", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    _, measured = read_assay(args.assay)
    code, raw, score = load(args.archive, measured)
    lo, hi = np.nanmin(raw, axis=2), np.nanmax(raw, axis=2)
    sign = (lo[:, 0] > hi[:, 1] + TOL).astype(int) - (lo[:, 1] > hi[:, 0] + TOL).astype(int)
    means = np.sign(np.diff(np.nanmean(raw, axis=2), axis=1)).reshape(-1, 2)
    assert (sign.reshape(-1, 2).prod(1) < 0).sum() <= (means.prod(1) < 0).sum()
    result = {"assay_sha256": hashlib.sha256(args.assay.read_bytes()).hexdigest(),
              "n_contexts": len(code), "robust_non_tie_contexts": int(np.count_nonzero(sign)),
              "mean_reversal": int((means.prod(1) < 0).sum()),
              "technical_reversal": int((sign.reshape(-1, 2).prod(1) < 0).sum()),
              "technical_reversal_ids": code[::2, :-1][sign.reshape(-1, 2).prod(1) < 0].tolist(),
              "scores": calibrations(score, raw, code, sign)}
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "ctg_models.npz", codes=code, technical=raw, technical_sign=sign, **score)
    (args.out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
