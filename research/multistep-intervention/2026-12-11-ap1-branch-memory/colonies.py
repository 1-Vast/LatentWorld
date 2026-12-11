"""Evaluate transfer of a terminal colony interaction across inhibitors."""

import json
import math
import sys
from pathlib import Path
from statistics import mean

import openpyxl


ARMS = ("lo1", "lo2", "lohi1", "lohi2")


def experiments(path, sheet, expected_keys):
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    counts = {}
    try:
        for row in workbook[sheet].values:
            label, count, key = row[3:6]
            if label not in ARMS:
                continue
            if key not in expected_keys or type(count) is not int or count < 0:
                raise ValueError(f"Unexpected count for {sheet}, {key}, {label}")
            experiment = counts.setdefault(key, {})
            if label in experiment:
                raise ValueError(f"Repeated arm for {sheet}, {key}, {label}")
            experiment[label] = count
    finally:
        workbook.close()
    if set(counts) != set(expected_keys) or any(set(c) != set(ARMS) for c in counts.values()):
        raise ValueError(f"Incomplete factorial design in {sheet}")
    return counts


def interaction(counts, transform):
    low_control, low_inhibitor, high_control, high_inhibitor = (
        transform(counts[arm]) for arm in ARMS
    )
    return high_inhibitor - high_control - (low_inhibitor - low_control)


def scores(target, estimate):
    return {
        "estimate": estimate,
        "absolute_error": abs(target - estimate),
        "direction_correct": estimate * target > 0,
    }


def evaluate(training, transfer, transform):
    train = {key: interaction(counts, transform) for key, counts in training.items()}
    target = {key: interaction(counts, transform) for key, counts in transfer.items()}
    pooled = mean(train.values())
    predictions = {}
    for key, value in target.items():
        predictions[key] = {"observed": value}
        for name, estimate in (("shared_or_direct", pooled), ("additive", 0), ("swapped", -pooled)):
            predictions[key][name] = scores(value, estimate)
    return {
        "jnk_observed": train,
        "jnk_leave_one_out": {
            key: scores(value, mean(other for k, other in train.items() if k != key))
            for key, value in train.items()
        },
        "t5224_transfer": predictions,
        "t5224_rmse": {
            name: math.sqrt(mean(row[name]["absolute_error"] ** 2 for row in predictions.values()))
            for name in ("shared_or_direct", "additive", "swapped")
        },
    }


def main(source, output):
    jnk = experiments(source / "main_source.xlsx", "Figure 2g", ("exp1516", "exp2112", "exp2536"))
    t5224 = experiments(source / "supplement_source.xlsx", "Supp Fig 3g", ("exp2180", "exp2181"))
    result = {"log1p": evaluate(jnk, t5224, math.log1p), "raw": evaluate(jnk, t5224, float)}
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
