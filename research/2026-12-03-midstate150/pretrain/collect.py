"""Summarize real GPU training and independent endpoint checks without exporting predictions."""

import json
from pathlib import Path


def read(file):
    return json.loads(file.read_text())


def training_stage(folder):
    record = read(folder / "pretrain.json")
    last = record["trace"][-1]
    return {
        "gpu": record["gpu"],
        "steps_per_arm": last["step"],
        "training_presentations_per_arm": record["training_presentations"],
        "wall_seconds": last["wall_seconds"],
        "training_wall_seconds_by_arm": last["training_wall"],
        "unique_training_cells": record["unique_training_cells"],
        "group_sizes": record["training_groups"],
        "source_fingerprints": record["hashes"],
    }


def summary(path):
    result = read(path / "results.json")
    return {
        "condition_count": result["label_count"],
        "sciplex": {
            axis: {
                model: {key: scores[key] for key in ("pcc_delta", "mse")}
                for model, scores in models.items()
            }
            for axis, models in result["sciplex"].items()
        },
        "sciplex_by_line_full": result["sciplex_by_line_full"],
        "forks": result["forks"],
        "independent_fork_checks": result["independent_fork_checks"],
        "natural": {
            k: {label: v[label] for label in ("rmse", "reference")}
            for k, v in result["natural"].items()
        },
        "checkpoints": result["checkpoints"],
    }


def main(root):
    stages = {k: training_stage(root / k) for k in ("run", "continued")}
    assert stages["run"]["group_sizes"] == stages["continued"]["group_sizes"]
    assert stages["run"]["source_fingerprints"] == stages["continued"]["source_fingerprints"]
    selection = read(root / "selected/selection.json")
    short, final = [summary(root / k) for k in ("early-eval", "final-eval")]
    visibility = {k: read(root / (k + "-visibility.json")) for k in ("early", "final")}
    for phase in ("early", "final"):
        assert visibility[phase]["drug_max_difference"] <= 1e-6
        assert max(visibility[phase]["open_refit"].values()) <= 3e-5
        assert visibility[phase]["measured_restart_change_rms"] > .01
    for arm, spec in selection["arms"].items():
        if spec["selected"] == "run":
            assert short["checkpoints"][arm + ".pt"] == final["checkpoints"][arm + ".pt"]
    report = {
        "stages": stages,
        "unique_training_cells": stages["run"]["unique_training_cells"],
        "total_wall_seconds": sum(s["wall_seconds"] for s in stages.values()),
        "total_presentations_per_arm": sum(s["training_presentations_per_arm"] for s in stages.values()),
        "selection": selection,
        "early": short,
        "final": final,
        "held_target_visibility": visibility,
    }
    (root / "pretrain-summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
