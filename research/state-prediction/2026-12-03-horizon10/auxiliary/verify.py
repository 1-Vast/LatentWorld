"""Recalculate every transfer score from predictions, historical raw Cuomo rows and baselines."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main(output, previous, source):
    holdout = json.loads((output / "test.json").read_text())
    frozen = json.loads((output / "frozen.json").read_text())
    original = json.loads((previous / "scores.json").read_text())["metrics"]
    assert hashlib.sha256((output / "frozen.json").read_bytes()).hexdigest() == holdout["frozen_sha256"]
    assert frozen["alpha"] == holdout["alpha"]
    with np.load(source) as d, np.load(output / "test-predictions.npz") as p:
        np.testing.assert_array_equal(p["genes"], d["genes"])
        row, day = p["rows"], p["origin"]
        assert len(set(zip(row, day))) == len(row) == 36
        np.testing.assert_array_equal(d["cu_experiment"][row], p["groups"])
        np.testing.assert_array_equal(d["cu_donor"][row], p["donors"])
        assert (d["cu_split"][row] == "test").all()
        raw = d["cu_mean"][row, day+2].astype(float)
        reference = (raw - raw.mean(1)[:,None]) / raw.std(1)[:,None]
        truth_diff = float(abs(reference - p["target"]).max())
        assert truth_diff < 4e-6
        mismatch, baseline = [], []
        for route in ("open", "direct", "direct_same"):
            for kind in ("paired", "permuted"):
                idx = int(np.argmin([v["rmse"] for v in frozen["dev"][route][kind]]))
                assert frozen["alpha"][route][kind] == frozen["grid"][idx]
            for kind, rec in holdout["test"][route].items():
                prediction = p[route + "_" + kind]
                rmse = np.linalg.norm(prediction - p["target"], axis=1) / np.sqrt(prediction.shape[1])
                vals = {g: float(rmse[p["groups"] == g].mean()) for g in set(p["groups"])}
                mismatch.extend(abs(vals[g] - rec["experiment"][g]) for g in vals)
                mismatch.append(abs(np.mean(list(vals.values())) - rec["rmse"]))
                if kind == "zero":
                    baseline.extend(abs(vals[g] - original[route]["groups"][g]) for g in vals)
        assert max(mismatch) < 1e-12 and max(baseline) < 1e-7
    summary = {"queries": 36, "groups": 3, "stages": [0,1], "max_truth_rebuild_difference": truth_diff,
               "max_score_difference": float(max(mismatch)), "max_archived_zero_difference": float(max(baseline))}
    (output / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "feature-panel"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    main(args.out, args.previous, args.feature_panel)
