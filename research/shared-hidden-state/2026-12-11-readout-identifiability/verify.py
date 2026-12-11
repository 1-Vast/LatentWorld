"""Rescore saved states and measure readout sensitivity to state rounding."""

import json
import sys
from pathlib import Path

import numpy as np

from branch import direct_prediction
from clock_branch import groups, panels, read_dose


def verify_natural(root):
    expected = json.loads((root/"summary.json").read_text(encoding="utf-8"))["studies"]
    checks = 0
    for name, report in expected.items():
        with np.load(root/(name.lower()+"_readouts.npz"), allow_pickle=False) as f:
            np.testing.assert_allclose((f["cut"]-f["offset"])/f["diag"], f["start"], atol=1e-12)
            for task, scores in report["outcomes"].items():
                for model, score in scores.items():
                    errors = []
                    for h in (0, 1):
                        pref = f"half{h}_{task}_"
                        e = (f[pref+"target"]-f[pref+model])**2
                        errors.append([e[f["group"] == g].mean() for g in np.unique(f["group"])])
                    np.testing.assert_allclose(np.sqrt(np.asarray(errors).mean()), score["rmse"], atol=1e-13)
                    checks += 1
    return checks


def verify_branch(root, data):
    expected = json.loads((root/"branch_scores.json").read_text(encoding="utf-8"))["held"]
    inputs = [read_dose(data / f"dose{i}.npz") for i in (1, 10)]
    checks = 0
    dtype_errors = {}
    basis = np.triu(np.ones((4, 4)))[:, :3]
    with np.load(root/"branch_predictions.npz", allow_pickle=False) as f:
        for hold, summary in expected.items():
            series, _, _ = panels(inputs, hold)
            _, test = groups(series, hold)
            errs, rounding = {}, {}
            for d, _, g, p, _, q, _ in test:
                key = f"{hold}_{d}_{g}_"
                coef = f[f"{hold}_{d}_coefficients"][1]
                mid = f[key+"state"]
                baseline = f[key+"same_head_only_saved"]
                np.testing.assert_allclose(direct_prediction(np.r_[1., mid]@coef), baseline, atol=1e-12)
                for dt in (np.float32, np.float16):
                    rounded = mid.astype(dt).astype(float)
                    rounded /= rounded.sum()
                    actual = direct_prediction(np.r_[1., rounded] @ coef)
                    change = ((actual[1]-actual[0])-(baseline[1]-baseline[0])) @ basis
                    rounding.setdefault(dt.__name__, []).append(
                        {"max_state_error": float(abs(rounded-mid).max()),
                         "max_branch_cdf_error": float(abs(change).max())})
                observation = np.array((p[3:], q[3:]))
                for model in summary["scores"]:
                    diff = (f[key+model]-observation) @ basis
                    errs.setdefault(model, []).append(dict(factual=np.mean(diff**2, axis=(0, 2)),
                                                          branch=np.mean((diff[1]-diff[0])**2, axis=1)))
            for model, reference in summary["scores"].items():
                for k in reference:
                    calc = np.sqrt(np.mean([e[k] for e in errs[model]], axis=0))
                    np.testing.assert_allclose(calc, reference[k], atol=1e-13)
                    checks += len(calc)
            dtype_errors[hold] = {dt: {k: max(r[k] for r in runs) for k in runs[0]}
                                  for dt, runs in rounding.items()}
    return checks, dtype_errors


if __name__ == "__main__":
    natural, branch, data = map(Path, sys.argv[1:])
    n = verify_natural(natural)
    b, error = verify_branch(branch, data)
    print(json.dumps({"natural_macro_replayed": n, "branch_scores_replayed": b,
                      "branch_cast_sensitivity_by_held_day": error}, indent=2))
