"""Recompute the held three-corner distribution and change scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit import quantile
from replay import distribution_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    d = json.loads((args.run / "scores.json").read_text())
    assert len(d["protected_files"]) == 17
    assert set(d["protected_files"]).isdisjoint(d["train_files"])
    result = {}
    with np.load(args.run / "predictions.npz", allow_pickle=False) as arr:
        for k, comparisons in d["comparisons"].items():
            mx = 0.
            n = 0
            truth = arr[k + "_truth"]
            truth_cut = arr[k + "_root_truth"]
            for label, score in comparisons.items():
                name = k + "_" + label
                pred = arr[name + "_pred"]
                if name + "_particles" in arr:
                    x = arr[name + "_particles"]
                    q = np.array([[quantile(z, arr["axes"]) for z in y] for y in x])
                    mx = max(mx, float(np.abs(q - pred).max()))
                    n += q.size
                m = distribution_metrics(pred, truth, arr[name + "_cut"], truth_cut)
                for key in m:
                    mx = max(mx, float(np.abs(np.asarray(m[key]) - score[key]).max()))
                    n += np.size(score[key])
            assert mx < 2e-12
            result[k] = {"checks": n, "max_absolute_difference": mx}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
