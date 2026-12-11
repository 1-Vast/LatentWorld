"""Verify the public files, stored paired losses and an exact matched-training identity."""
import hashlib
import json
from itertools import combinations
import re

import numpy as np

from run import DATA, HERE, fit_ridge


def run():
    reference = {"cell_metadata_cols.tsv": "c2e1fd0b1b268047bdcbdbb2f6dab0cb",
                 "raw_counts.csv.zip": "86044a350cc08ec7c0ad4068206bda0e",
                 "log_normalised_counts.csv.zip": "4b1a8301fb0053c6f825aa3205b01938"}
    observed = {}
    for filename, expected in reference.items():
        with (DATA / filename).open("rb") as stream:
            observed[filename] = hashlib.file_digest(stream, "md5").hexdigest()
        assert observed[filename] == expected
    receipt = json.loads((HERE / "results.json").read_text())
    units = np.array(receipt["test_units"])
    losses = np.load(HERE / "paired-mse.npz", allow_pickle=False)
    gap = 0.
    for name in losses.files:
        phase, key = name.split("__")
        panel = losses[name]
        assert panel.shape == (64, 18)
        unit_values = [panel[:, units == u].mean(1)**0.5 for u in sorted(set(units))]
        actual = np.stack(unit_values).mean()
        gap = max(gap, abs(actual - receipt[phase][key]["macro_rmse"]))
    assert gap < 1e-12 and len(losses.files) == receipt["loss_records"]

    # Explicitly enumerate all 2-cell training acquisitions on a small finite population.
    # Weighted augmented least squares solves the original unaveraged-input loss.
    rng = np.random.default_rng(361)
    x = rng.normal(size=(3, 5, 3))
    y = rng.normal(size=(3, 4))
    pairs = list(combinations(range(5), 2))
    a = np.array([x[:, p, :].mean(1) for p in pairs]).reshape(-1, 3)
    b = np.tile(y, (len(pairs), 1))
    design = np.column_stack((a, np.ones(len(a)))) / np.sqrt(len(pairs))
    penalty_rows = np.column_stack((np.eye(3), np.zeros(3)))
    explicit = np.linalg.lstsq(np.vstack((design, penalty_rows)),
                               np.vstack((b/np.sqrt(len(pairs)), np.zeros((3, 4)))), rcond=None)[0]
    cov = np.stack([np.cov(pop.T, ddof=1) for pop in x]) * (1/2 - 1/5)
    weights, bias = fit_ridge(x.mean(1), y, cov)
    fit_gap = float(np.abs(np.vstack((weights, bias)) - explicit).max())
    assert fit_gap < 1e-12
    for doc in ("PROTOCOL.md", "REPORT.md"):
        links = re.findall(r"\[[^]]*\]\(([^)]+)\)", (HERE / doc).read_text(encoding="utf-8"))
        assert all((HERE / t).exists() for t in links if "://" not in t)
    output = dict(zenodo_md5=observed, paired_loss_arrays_verified=len(losses.files),
                  macro_rmse_maxdiff=gap, matched_fit_enumeration_maxdiff=fit_gap)
    (HERE / "verification.json").write_text(json.dumps(output, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    run()
