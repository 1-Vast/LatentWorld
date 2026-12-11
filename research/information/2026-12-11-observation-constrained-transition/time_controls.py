"""Stronger direct time extrapolation and no-history controls for the ERK replay."""

import argparse
import csv
from pathlib import Path

import numpy as np

from erk_probe import CUT, OUTCOME, START, encode, raw_panel
from kernel import project, ridge_predict


def side_by_side(source_path, main_path, out):
    train_panel, test_panel = (raw_panel(source_path / f"dose{x}.npz") for x in (10, 1))
    table = []
    out.mkdir(exist_ok=True, parents=True)
    for day in sorted({r["day"] for r in train_panel}):
        train = [row for row in train_panel if row["day"] != day]
        seen = np.concatenate([row["level"][:, CUT][np.isfinite(row["slope"][:, CUT])] for row in train])
        variation = np.concatenate([row["slope"][:, CUT] for row in train])
        level, slope = np.quantile(seen, [.25, .5, .75]), np.nanmedian(variation)
        htrain = np.stack([encode(row, level, slope)[1] for row in train])
        for dose, data in ((10, train_panel), (1, test_panel)):
            tests = [r for r in data if r["day"] == day]
            histories = [encode(row, level, slope)[1] for row in tests]
            common = np.mean([np.mean([h for row,h in zip(tests, histories) if row["action"] == a],
                                      axis=0) for a in (0, 1)], axis=0)
            groups = [np.flatnonzero(np.array([r["action"] for r in train]) == a) for a in (0, 1)]
            for mode, start in (("open", START), ("measured", CUT)):
                with np.load(main_path / f"erk_{day}_{dose}_{mode}_K3.npz") as a:
                    dense, truth, kernels = a["dense_prediction"], a["actual"], a["kernels"]
                two_hours = []
                for ids in groups:
                    x = htrain[ids, start]
                    two_hours.append(np.stack([ridge_predict(x, htrain[ids, CUT+t], common[start:start+1])[0]
                                               for t in (1, 2)]))
                short = np.stack(two_hours)
                step = short[:, 1] - short[:, 0]
                direct_linear = np.concatenate([short, np.stack([project(short[:,1]+step),
                                                                 project(short[:,1]+2*step)], axis=1)], axis=1)
                direct_hold = np.concatenate([short, np.repeat(short[:, 1:2], 2, axis=1)], axis=1)
                controls = {"direct_linear": direct_linear, "direct_hold": direct_hold, "dense": dense}
                if mode == "open":
                    for name, state in (("skip", common[START]),
                                        ("source_prior", htrain[:, START].mean(0) @ kernels[0] @ kernels[0])):
                        controls[name] = np.stack([[state @ np.linalg.matrix_power(k, t)
                                                   for t in (1, 2, 3, 4)] for k in kernels])
                for name, pred in controls.items():
                    assert np.all(pred >= 0) and np.allclose(pred.sum(-1), 1)
                    d = ((pred[1] - pred[0]) - (truth[1] - truth[0])) @ OUTCOME
                    table.append(dict(day=day,dose=dose,mode=mode,model=name,
                                      seen_mse=np.mean(d[:2]**2),new_horizon_mse=np.mean(d[2:]**2)))
                np.savez_compressed(out / f"controls_{day}_{dose}_{mode}.npz", actual=truth, **controls)
    with (out / "ERK_TIME_CONTROLS.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("main", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    side_by_side(args.source, args.main, args.output)
