"""Recalculate compact-state scores from the saved states and readouts."""

import json
from pathlib import Path
import sys

import numpy as np


def check(directory):
    scores = json.loads((directory / "scores.json").read_text(encoding="utf-8"))
    inputs, outputs = scores["input_genes"], scores["held_readout_genes"]
    assert len(set(inputs)) == 179 and len(set(outputs)) == 128
    assert not set(inputs) & set(outputs)
    by_cut = {k: {} for k in range(3)}
    largest_replay_error = 0.0
    for row in scores["folds"]:
        i, j, k = row["held_mice_positions"]
        with np.load(directory / f"fold_{i}_{j}_{k}.npz", allow_pickle=False) as pack:
            assert pack["input_genes"].tolist() == inputs and pack["output_genes"].tolist() == outputs
            cut, truth = pack["observed_output_cut"], pack["truth"]
            assert truth.shape == (6, 128)
            mu = pack["forecast_early_baseline"][0]
            for label, expected in row["models"].items():
                start, end = pack[f"forecast_{label}"]
                if f"state_{label}" in pack:
                    z = pack[f"state_{label}"]
                    decoder = pack[f"decoder_{label}"]
                    half = row["q"] ** (17.5 / 36)
                    resumed = mu + ((z * half) * half) @ decoder
                    largest_replay_error = max(largest_replay_error, float(np.max(abs(resumed - end))))
                observed_change = truth.mean(axis=0) - cut
                errors = {
                    "endpoint_mse": float(np.mean((truth - end) ** 2)),
                    "late_change_mse": float(np.mean((observed_change - (end - start)) ** 2)),
                    "estimated_cut_mse": float(np.mean((cut - start) ** 2)),
                }
                assert all(np.isclose(value, expected[key], rtol=1e-12, atol=1e-14)
                           for key, value in errors.items())
                by_cut[k].setdefault(label, []).append(errors)
    assert largest_replay_error < 1e-12
    assert all(len(rows) == 9 for labels in by_cut.values() for rows in labels.values())
    return {
        "disjoint_panels": [len(inputs), len(outputs)],
        "folds_recomputed": len(scores["folds"]),
        "same_action_replay_max": largest_replay_error,
        "held_day57_recipient_position": {
            k: {label: {key.replace("_mse", "_rmse"): float(np.sqrt(np.mean([r[key] for r in rows])))
                        for key in rows[0]} for label, rows in labels.items()}
            for k, labels in by_cut.items()
        },
    }


if __name__ == "__main__":
    result = check(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
