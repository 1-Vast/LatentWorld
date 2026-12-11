"""Require unchanged decisions and numerical equivalence across repeated fits."""

import argparse
import json
from pathlib import Path

import numpy as np


def deviation(old, new):
    if isinstance(old, dict):
        assert set(old) == set(new)
        return max((deviation(old[k], new[k]) for k in old), default=0.)
    if isinstance(old, list):
        assert len(old) == len(new)
        return max((deviation(a, b) for a, b in zip(old, new)), default=0.)
    if isinstance(old, float):
        return abs(old - new)
    assert old == new
    return 0.


def choices(x):
    if x.ndim == 3 and x.shape[-1] == 2:
        x = x[..., 0] - x[..., 1]
    return np.where(abs(x) <= 1e-12, 0, np.sign(x))


def compare(first, second):
    assert {p.name for p in first.iterdir()} == {p.name for p in second.iterdir()}
    max_array_error, decisions = 0., 0
    for path in sorted(first.glob("*.npz")):
        with np.load(path) as a, np.load(second / path.name) as b:
            assert set(a.files) == set(b.files)
            for key in a.files:
                left, right = a[key], b[key]
                if left.dtype.kind not in ("c", "f"):
                    assert np.array_equal(left, right)
                    continue
                assert np.allclose(left, right, atol=5e-8, rtol=0., equal_nan=True), (path, key)
                delta = np.abs(left - right)
                max_array_error = max(max_array_error, float(np.max(np.nan_to_num(delta))))
                mda = key.startswith("forecast_")
                emond = left.ndim == 3 and left.shape[1:] == (4, 2)
                if mda or (emond and key != "actual"):
                    assert np.array_equal(choices(left), choices(right)), (path, key)
                    decisions += choices(left).size
    error = deviation(json.loads((first / "scores.json").read_text()),
                      json.loads((second / "scores.json").read_text()))
    assert error < 5e-8
    return {"maximum_array_difference": max_array_error, "maximum_score_difference": error,
            "matching_policy_decisions": decisions}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.first, args.second), indent=2))


if __name__ == "__main__":
    main()
