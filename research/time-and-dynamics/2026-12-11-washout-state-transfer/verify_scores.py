"""Recompute RNA error for each independent 6-hour culture and each observed cut."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def verify(directory):
    scores = json.loads((directory / "scores.json").read_text(encoding="utf-8"))
    by_endpoint = defaultdict(list)
    by_cut = defaultdict(list)
    assert len(scores["folds"]) == 27
    for row in scores["folds"]:
        early_ref, origin, cut = row["held_positions"]
        with np.load(directory / f"fold_{early_ref}_{origin}_{cut}.npz", allow_pickle=False) as pack:
            future = pack["held_endpoints"]
            middle = pack["held_cut"]
            actual_change = future.mean(0) - middle
            for label, reported in row["models"].items():
                saved_mid, open_end, updated_end = pack[label]
                for arm, start, end in (("open", saved_mid, open_end), ("updated", middle, updated_end)):
                    endpoint_error = np.mean((future - end) ** 2, axis=1)
                    change_error = float(np.mean((actual_change - (end - start)) ** 2))
                    assert np.isclose(endpoint_error.mean(), reported[f"day6h_endpoint_{arm}_mse"])
                    assert np.isclose(change_error, reported[f"late_change_{arm}_mse"])
                    for i, error in enumerate(endpoint_error, start=1):
                        by_endpoint[scores["samples"][f"W6H{i}"], label, arm].append(float(error))
                    by_cut[scores["samples"][f"W1H{cut+1}"], label, arm].append(change_error)
    result = {}
    for title, groups, repetitions in (("endpoint", by_endpoint, 27), ("change", by_cut, 9)):
        output = {}
        for (unit, label, arm), values in groups.items():
            assert len(values) == repetitions
            output.setdefault(unit, {}).setdefault(label, {})[arm] = float(np.sqrt(np.mean(values)))
        result[title] = output
    return result


if __name__ == "__main__":
    result = verify(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
