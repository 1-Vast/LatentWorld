"""Recompute the archived contrasts and saved-state predictions."""

import json
from pathlib import Path
import sys

import numpy as np

from bulk_flow import BLOCKS, FISH, SUFFIXES


def verify(results):
    report = json.loads((results / "scores.json").read_text(encoding="utf-8"))
    keys = set()
    max_error = 0.0
    genes_checked = 0
    floor = []
    for fold in report["folds"]:
        block = BLOCKS.index(fold["block"])
        actions = [SUFFIXES.index(name) for name in fold["suffixes"]]
        key = (block, *actions)
        keys.add(key)
        with np.load(results / ("fold_%d_%d_%d.npz" % key)) as archive:
            assert len(archive["genes"]) == fold["genes"] and not FISH.intersection(archive["genes"])
            genes_checked += fold["genes"]
            gains = archive["scale"][actions]
            assert np.all((gains > 0) & (gains <= 1))
            state = archive["state"][block] * np.sqrt(gains)
            replayed = ((state * np.sqrt(gains)) @ archive["axes"]) * archive["typical"]
            delta = float(np.max(np.abs(replayed - archive["positive_flow"])))
            max_error = max(max_error, delta)
            assert delta < 1e-10
            truth = np.diff(archive["actual"], axis=0)[0]
            predicted = np.diff(replayed, axis=0)[0]
            axes = archive["axes"]
            projected = (truth @ axes.T) @ axes
            total = float(np.mean(truth ** 2))
            unsupported = float(np.mean((truth - projected) ** 2))
            in_span = float(np.mean((projected - predicted) ** 2))
            assert np.isclose(unsupported + in_span, np.mean((truth - predicted) ** 2), atol=1e-12)
            floor.append((fold["block"], total, unsupported, in_span))
            for method, recorded in fold["metrics"].items():
                estimate = archive["swapped"] if method == "swap" else archive[method]
                residual = estimate - archive["actual"]
                contrast = np.mean(residual ** 2)
                double_difference = np.mean(np.diff(residual, axis=-2) ** 2)
                assert np.allclose([contrast, double_difference],
                                   [recorded["contrast_mse"], recorded["double_difference_mse"]],
                                   atol=1e-12, rtol=1e-12)
    assert len(keys) == len(report["folds"]) == 24
    assert len(report["sample_counts"]) == 32 and sum(report["sample_counts"].values()) == 94
    breakdown = {}
    for block in (*BLOCKS, "all"):
        total, unsupported, in_span = np.mean([row[1:] for row in floor if block in (row[0], "all")], 0)
        breakdown[block] = {"observed_dd_mse": total, "off_readout_span_dd_mse": unsupported,
                            "within_readout_prediction_dd_mse": in_span}
    return {"folds": len(keys), "fold_gene_entries": genes_checked,
            "max_saved_state_replay_error": max_error, "checked": True,
            "post_readout_oracle_decomposition": breakdown}


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
