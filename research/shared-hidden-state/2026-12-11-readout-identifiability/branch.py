"""Read the same early-horizon treatments from saved EKAR middle states."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from clock_branch import errors, groups, panels, predict, read_dose, simplex


def solve(x, y, train_days):
    days, inverse, counts = np.unique(train_days, return_inverse=True, return_counts=True)
    w = 1. / (len(days)*counts[inverse])
    reg = np.diag([0., .005, .005, .005, .005])
    return np.linalg.solve(x.T @ (w[:, None]*x) + reg, x.T @ (w[:, None]*y))


def direct_prediction(early):
    first = simplex(early.reshape(2, 2, 4))
    return np.concatenate([first, np.repeat(first[:, -1:], 6, axis=1)], axis=1)


def summarize(rows):
    a = np.sqrt(np.mean(rows, axis=0))
    return {"factual": a[0].tolist(), "branch": a[1].tolist()}


def main(data, frozen, out):
    inputs = [read_dose(data / f"dose{i}.npz") for i in (1, 10)]
    out.mkdir(exist_ok=True, parents=True)
    report, bank = {}, {}
    max_err = 0.
    for hold in ("1", "2", "3"):
        series, _, _ = panels(inputs, hold)
        train, test = groups(series, hold)
        with np.load(frozen / f"operators_{hold}.npz", allow_pickle=False) as f:
            gen = f["branch"]
        k = np.empty_like(gen)
        for d in (0, 1):
            for a in (0, 1):
                k[d, a] = expm(.5*gen[d, a])
        scores, diag = {}, {}
        for d in (0, 1):
            transport = expm(gen[d, 0])
            diag[str(d)] = float(np.linalg.cond(transport))
            aug = np.eye(5)
            aug[1:, 1:] = transport
            coef, pulled, raw = [], [], []
            days = sorted({day for _, day, _, *_ in train})
            bias = []
            for a in (0, 1):
                rows = [(day, v) for (dd, day, aa, _, _), (v, _) in series.items()
                        if d == dd and a == aa and day != hold]
                day_ids = np.array([d for d, _ in rows])
                start = np.array([np.r_[1., v[0]] for _, v in rows])
                y = np.array([v[3:5].ravel() for _, v in rows])
                beta = solve(start, y, day_ids)
                coef.append(beta)
                pulled.append(np.linalg.solve(aug, beta))
                raw.append(solve(start @ aug, y, day_ids))
                residuals = []
                for _, day, _, p, _, q, _ in [item for item in train if item[0] == d]:
                    expected = (p if a == 0 else q)[3:5]
                    native = predict((p[0]+q[0])/2, k, d, hmax=2)[a, 1:]
                    residuals.append((day, expected-native))
                b = np.mean([np.mean([r for dd, r in residuals if dd == day], axis=0)
                             for day in days], axis=0)
                bias.append(np.vstack((b, np.broadcast_to(b[-1], (6, 4)))))
            coef, pulled, raw, bias = map(np.array, (coef, pulled, raw, bias))
            bank[f"{hold}_{d}_coefficients"] = np.stack([coef, pulled, raw])
            for dd, _, g, p, _, q, _ in test:
                if d != dd:
                    continue
                start = (p[0]+q[0])/2
                saved_mid = start @ transport
                current = np.r_[1., saved_mid]
                from_start = np.r_[1., start] @ coef
                from_cut = current @ pulled
                max_err = max(max_err, float(abs(from_cut-from_start).max()))
                physical = predict(start, k, d, mid=saved_mid, hmax=8)[:, 1:]
                methods = {"original": physical, "start_direct": direct_prediction(from_start),
                           "same_head_only_saved": direct_prediction(from_cut),
                           "new_raw_saved_head": direct_prediction(current @ raw),
                           "original_with_early_bias": simplex(physical+bias)}
                bank[f"{hold}_{d}_{g}_state"] = saved_mid
                bank.update({f"{hold}_{d}_{g}_{method}": val for method, val in methods.items()})
                for method, val in methods.items():
                    scores.setdefault(method, []).append(errors(val, p, q))
        report[hold] = {"condition_number_by_dose": diag, "scores": {m: summarize(v) for m, v in scores.items()}}
    assert max_err < 1e-9
    np.savez_compressed(out/"branch_predictions.npz", **bank)
    (out/"branch_scores.json").write_text(json.dumps({"maximum_equivalent_readout_diff": max_err,
                                                     "held": report}, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:]))
