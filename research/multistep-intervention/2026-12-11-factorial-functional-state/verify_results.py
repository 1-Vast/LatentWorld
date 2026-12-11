"""Independently recompute the reported contrasts from archived full predictions."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def flatten_difference(values):
    values = np.asarray(values)
    return values[0, 0] - values[0, 1] - values[1, 0] + values[1, 1]


def verify(root):
    group = root / "factorial_archive"
    summaries = read(group / "summary.json")
    predictions = read(group / "predictions.json")
    assert len(summaries["cases"]) == len(predictions) == 72
    assertion_error, count = 0., 0
    for case, full in zip(summaries["cases"], predictions):
        for k in ("system", "scope", "dose", "prefix", "mixes", "routes", "training"):
            assert case[k] == full[k]
        assert not set(case["mixes"]) & set(case["training"])
        assert len(case["training"]) == (1 if case["scope"] == "seed" else 2)
        np.testing.assert_allclose(sum(case["decomposition"].values()), case["total_truth"], atol=1e-12)
        for name, (total, typed) in full["predictions"].items():
            values = np.r_[flatten_difference(total), flatten_difference(typed)]
            record = case["score"][name]
            wanted = np.r_[record["total"], record["typed"]]
            assertion_error = max(assertion_error, float(np.max(abs(values-wanted))))
            count += 1
        for name in ("constant_open","age_open"):
            np.testing.assert_allclose(case["score"][name]["typed"], [0.,0.], atol=1e-12)
    data = read(root / "wells" / "summary.json")
    assert sum(v["cases"] for k, v in data.items() if k.endswith("/after")) == 72
    assert sum(v["cases"] for k, v in data.items() if k.endswith("/before")) == 72
    a204 = root / "a204_checked"
    rep = read(a204 / "summary.json")
    fold_predictions = read(a204 / "predictions.json")
    assert len(fold_predictions) == 6
    out_a = 0.
    for name, rows in rep["folds"].items():
        for row in rows:
            source = fold_predictions[row["fold"]]
            pred = np.asarray(source["forecasts"][name]).reshape(2,2,2)
            truth = np.asarray(source["truth"]).reshape(2,2,2)
            delta = flatten_difference(pred-truth)
            out_a = max(out_a, float(np.max(abs(delta**2-row["double_mse"]))))
    assert max(assertion_error, out_a) < 1e-12
    return dict(culture_quadruples=72, reconstructed_prediction_sets=count,
                max_reconstruction_error=assertion_error, a204_held_rectangles=6,
                a204_max_mse_error=out_a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(verify(args.runs), indent=2)+"\n", encoding="utf-8")
