"""Independently recompute reported scores and compare repeat predictions."""
import hashlib
import json
from pathlib import Path

import numpy as np


first, second = Path("locked"), Path("replay")
same = 0
errors = []
for panel in ("dynamic", "hash"):
    with np.load(first / (panel + ".npz")) as a, np.load(second / (panel + ".npz")) as b:
        assert set(a.files) == set(b.files)
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name])
            same += 1
        scores = json.loads((first / "summary.json").read_text())["rmse"]
        for hour in (24, 48):
            truth = np.load(first / f"{panel}-observed{hour}.npy")
            for name, expected in scores[f"{panel}-{hour}"].items():
                for prediction, y, value in zip(a[name], truth, expected):
                    rmse = np.linalg.norm(prediction - y) / np.sqrt(len(y))
                    errors.append(abs(rmse - value))
    assert (first / (panel + "-config.json")).read_bytes() == (second / (panel + "-config.json")).read_bytes()
assert (first / "summary.json").read_bytes() == (second / "summary.json").read_bytes()
assert max(errors) < 1e-12
receipt = {"arrays_equal": same, "independent_scores": len(errors), "max_rmse_difference": max(errors),
           "configurations_match": True, "summary_sha256": hashlib.sha256((first / "summary.json").read_bytes()).hexdigest()}
Path("verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
