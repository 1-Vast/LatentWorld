"""Verify that half-day June schedules share the same fold-frozen initial state."""
import argparse
import json
from pathlib import Path

import numpy as np

from replay import projection, uniformize


def verify(file, summary):
    diff = []
    with np.load(file, allow_pickle=False) as s:
        truth = s["truth"].transpose(0, 2, 1, 3)
        for model in ("constant", "coarse", "coarse_refit", "phase", "phase_tied", "uniform"):
            q = s["Q_" + model]
            c = projection(len(q[0]))
            start = s["start_" + model]
            diff.append(np.max(abs(start @ c - s["early"])))
            half = np.array([uniformize(z, 0.25) @ uniformize(z, 0.25) for z in q])
            cut = np.array([start @ v for v in half])
            diff.append(np.max(abs(cut - s["cut_" + model])))
            post = uniformize(q[0], 1.)
            pred = np.stack([cut @ c, cut @ post @ c, cut @ post @ post @ c], axis=1)
            diff.append(np.max(abs(pred - s["pred_" + model])))
        for label, values in summary["scores"].items():
            pred = s["pred_" + label]
            residual = (pred[1] - pred[0]) - (truth[1] - truth[0])
            metric = [np.linalg.norm(day) / np.sqrt(day.size) for day in residual]
            diff.append(np.max(abs(np.array(metric) - values["branch_rmse"])))
        assert max(diff) < 2e-12
        return {"checks": len(diff), "max_absolute_error": float(max(diff))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    scores = json.loads((args.run / "scores.json").read_text())
    print(json.dumps({name: verify(args.run / f"{name}.npz", values)
                      for name, values in scores["source_fits"].items()}, indent=2))


if __name__ == "__main__":
    main()
