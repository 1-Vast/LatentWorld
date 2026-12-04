"""Independently verify outputs of two fresh runs and all aggregate RNA scores."""
import json
from pathlib import Path

import numpy as np


def check():
    root = Path(".")
    replay = root / "replay"
    files = sorted((root / "archive-pred").glob("*.npz")) + sorted((root / "ext-lock").glob("*.npz"))
    arrays = 0
    for f in files:
        with np.load(f) as a, np.load(replay / f) as b:
            assert a.files == b.files
            for name in a.files:
                np.testing.assert_array_equal(a[name], b[name])
                arrays += 1
    archive = json.loads((root / "archive-summary.json").read_text())
    out = json.loads((root / "external-summary.json").read_text())
    discrepancies = []
    for label, records in archive.items():
        panel = label.split("_")[1]
        for study in records:
            path = root / "archive-pred" / (study["study"] + "_" + panel + ".npz")
            with np.load(path) as data:
                for m, rounded in study["rmse"].items():
                    rmse = np.linalg.norm(data[m] - data["target"])/8
                    discrepancies.append(abs(rounded - rmse))
    for panel, records in out["rmse"].items():
        y = np.load(root / "ext-lock" / (panel + "-observed.npy"))
        with np.load(root / "ext-lock" / (panel + ".npz")) as data:
            for m, reported in records.items():
                rmses = np.linalg.norm(data[m]-y, axis=1)/8
                discrepancies.extend(abs(rmses - reported).tolist())
    assert max(discrepancies) < 1e-10
    assert (root/"archive-summary.json").read_bytes() == (replay/"archive-summary.json").read_bytes()
    assert (root/"external-summary.json").read_bytes() == (replay/"external-summary.json").read_bytes()
    out = dict(fresh_runs=2, replayed_files=len(files), replayed_arrays=arrays, identical=True,
               independent_rmse=len(discrepancies), maximum_difference=float(max(discrepancies)))
    (root/"verification.json").write_text(json.dumps(out, indent=2)+"\n")


if __name__ == "__main__":
    check()
