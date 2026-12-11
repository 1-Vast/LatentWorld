"""Replay the saved RNA state and score the held physical-age contrast."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply


def rmse(x):
    return float(np.linalg.norm(x) / np.sqrt(x.size))


def check(file, score):
    largest = 0.
    n = 0
    with np.load(file, allow_pickle=False) as saved:
        obs = saved["truth"]
        ages = saved["source_off_pairs"].sum(axis=1)
        assert 14 not in ages
        assert set(saved["source_off_pairs"][:, 0]) == set(saved["source_ages"])
        ol = obs[1] - obs[0]
        early = saved["near_truth"][1] - saved["near_truth"][0]
        for method in ("no_memory", "clock", "RNA_path"):
            off, on = saved[method + "_matrix"]
            start = saved[method + "_D2"]
            computed = expm_multiply(2 * on, start)
            largest = max(largest, np.max(abs(computed - saved[method + "_open_D4"])))
            n += len(start)
            for key in (k[:-3] for k in saved.files if k.startswith(method + "_") and k.endswith("_D4")):
                prefix = saved[key + "_D4"]
                late = expm_multiply(3 * on, expm_multiply(3 * on, prefix))
                ends = np.stack([expm_multiply(10 * off, prefix), expm_multiply(4 * off, late)])
                near = np.array([[expm_multiply(i * matrix, prefix) for i in (2, 4, 6)]
                                 for matrix in (off, on)])
                for h, states in (("ends", ends), ("near", near)):
                    prediction = saved["base"] + states[..., :4] @ saved["basis"]
                    largest = max(largest, np.max(abs(prediction - saved[key + "_" + h])))
                    n += prediction.size
        shifts = {}
        for key, measures in score.items():
            if key + "_ends" in saved:
                p = saved[key + "_ends"]
                d = p[1] - p[0]
                p_early = saved[key + "_near"]
                z = p_early[1] - p_early[0]
            else:
                d = np.zeros_like(ol)
                z = np.zeros_like(early)
            largest = max(largest, abs(rmse(d - ol) - measures["D14_schedule_rmse"]),
                          max(abs(np.array([rmse(x) for x in z - early]) - measures["near_branch_rmse"])),
                          abs(rmse(d - ol - z[2] + early[2]) -
                              measures["common_off_D10_to_D14_contrast_change_rmse"]))
            n += 5
            shifts[key] = rmse(d)
        assert largest < 3e-11
        return {"checked_values": n, "max_absolute_error": float(largest),
                "held_D14_truth_change_rms": rmse(ol), "predicted_D14_change_rms": shifts}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    scores = json.loads((args.run / "scores.json").read_text())
    print(json.dumps({name: check(args.run / (name + ".npz"), result) for name, result in scores.items()},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
