"""Attribute the change-score gap using cached cut and endpoint readouts."""

import itertools
import json
from pathlib import Path
import sys

import numpy as np


def attribution(directory):
    result = {}
    for label in ("static_2", "target_pca_2", "stage_direction_2", "full_direct"):
        scores = {pair: [] for pair in itertools.product(("observed", "template"), repeat=2)}
        for path in sorted(directory.glob("fold_*.npz")):
            with np.load(path, allow_pickle=False) as pack:
                truth = pack["truth"].mean(0) - pack["observed_output_cut"]
                observed = pack[f"forecast_{label}"]
                template = pack[f"forecast_{label}_skip_cut"]
                predictions = {"observed": observed, "template": template}
                for start, end in scores:
                    estimate = predictions[end][1] - predictions[start][0]
                    scores[start, end].append(float(np.mean((truth - estimate) ** 2)))
        assert all(len(values) == 27 for values in scores.values())
        a, b = "observed", "template"
        errors = {pair: float(np.mean(values)) for pair, values in scores.items()}
        cut_effect = ((errors[b, b] - errors[a, b]) + (errors[b, a] - errors[a, a])) / 2
        end_effect = ((errors[b, b] - errors[b, a]) + (errors[a, b] - errors[a, a])) / 2
        assert np.isclose(cut_effect + end_effect, errors[b, b] - errors[a, a])
        result[label] = {"hybrid_change_rmse": {f"{start}_cut__{end}_endpoint": error ** 0.5
                                                for (start, end), error in errors.items()},
                         "mse_gain_from_cut_readout": cut_effect, "mse_gain_from_end_readout": end_effect}
    return result


if __name__ == "__main__":
    result = attribution(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
