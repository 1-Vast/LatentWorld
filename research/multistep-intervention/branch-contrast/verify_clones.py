"""Recompute LARRY contrast scores and swap summaries from archived arrays."""

import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(actual, reported, label):
    np.testing.assert_allclose(actual, reported, atol=1e-10, rtol=0, err_msg=label)


def check_scores(prediction, truth, reported, label):
    errors = prediction - truth
    row_rmse = np.linalg.norm(errors, axis=1) / np.sqrt(errors.shape[1])
    pooled_mse = float(row_rmse @ row_rmse / len(row_rmse))
    mean_error = errors.mean(axis=0)
    mean_mse = float(mean_error @ mean_error / errors.shape[1])
    residual = errors - mean_error
    residual_mse = float(np.linalg.norm(residual) ** 2 / errors.size)
    truth_variance = float(np.linalg.norm(truth - truth.mean(axis=0)) ** 2 / truth.size)
    check(pooled_mse, mean_mse + residual_mse, label)
    check([row_rmse.mean(), np.sqrt(pooled_mse), np.sqrt(mean_mse), np.sqrt(residual_mse),
           np.sqrt(truth_variance), 1 - residual_mse / truth_variance],
          [reported[key] for key in ("rmse", "pooled_rmse", "mean_error_rms", "clone_residual_rmse",
                                    "clone_truth_residual_rms", "clone_residual_skill")], label)
    return {"macro_rmse": float(row_rmse.mean()), "pooled_mse": pooled_mse, "mean_mse": mean_mse,
            "residual_mse": residual_mse, "residual_skill": 1 - residual_mse / truth_variance,
            "residual_macro_rmse": float(np.linalg.norm(residual, axis=1).mean() / np.sqrt(errors.shape[1]))}


def check_swaps(cost, report, prefix, label):
    n = len(cost)
    assert cost.shape == (n, n) and np.isfinite(cost).all() and (cost >= 0).all(), label
    own = np.diag(cost)
    wrong = cost[~np.eye(n, dtype=bool)].reshape(n, n - 1).mean(axis=1)
    delta = own - wrong
    comparison = report[prefix + "own_minus_wrong"]
    check([own.mean(), wrong.mean(), delta.mean()],
          [report[prefix + "own_rmse"], report[prefix + "wrong_rmse"], comparison["rmse_difference"]], label)
    assert comparison["improved"] == np.count_nonzero(delta < -1e-12), label
    assert comparison["tied"] == np.count_nonzero(np.abs(delta) <= 1e-12), label
    if not prefix:
        assignments = np.array(list(permutations(range(n))))
        assigned_rmse = cost[np.arange(n), assignments].mean(axis=1)
        assert len(assigned_rmse) == report["permutations"], label
        check([assigned_rmse.mean(), np.mean(assigned_rmse <= own.mean() + 1e-12)],
              [report["permutation_mean"], report["identity_fraction_as_good_or_better"]], label)
    return {"own_rmse": float(own.mean()), "wrong_rmse": float(wrong.mean()),
            "own_better_count": int(np.count_nonzero(delta < -1e-12))}


def verify(result_dir, larry):
    archive_path = result_dir / "clone-reuse-predictions.npz"
    freeze_path = result_dir / "clone-freeze.json"
    results = json.loads((result_dir / "clone-reuse.json").read_bytes())
    freeze = json.loads(freeze_path.read_bytes())
    assert digest(archive_path) == results["predictions_sha256"]
    assert digest(freeze_path) == results["freeze_sha256"]
    assert digest(larry) == freeze["sha256"]["larry.npz"]
    with np.load(larry, allow_pickle=False) as old:
        rna, counts, roles, clones, arms = (old[key] for key in ("x", "count", "split", "clone", "arms"))
    assert list(arms) == ["G-csf", "M-csf"]
    receipt = {"predictions_sha256": results["predictions_sha256"], "larry_sha256": freeze["sha256"]["larry.npz"]}
    with np.load(archive_path, allow_pickle=False) as new:
        for tag, n, required in (("paired", 8, [0, 3, 4]), ("complete", 3, [0, 1, 2, 3, 4])):
            chosen = (roles == "test") & np.all(counts[:, required] > 0, axis=1)
            truth = rna[chosen, 3] - rna[chosen, 4]
            report = results[tag]
            assert len(truth) == report["clones"] == n
            np.testing.assert_array_equal(clones[chosen], new[tag + "_clone"])
            np.testing.assert_array_equal(truth, new[tag + "_truth"])
            scores = {}
            swap_cases = {}
            for name, row in report["scores"].items():
                prediction = new[tag + "_p_" + name]
                assert prediction.shape == truth.shape and np.isfinite(prediction).all()
                scores[name] = check_scores(prediction, truth, row, f"{tag}/{name}")
            for name, row in report["swaps"].items():
                case = f"{tag}/{name}"
                raw = check_swaps(new[tag + "_swap_" + name], row, "", case)
                centered = check_swaps(new[tag + "_centered_swap_" + name], row, "centered_", case)
                model = "restart" if name.startswith("measured") else "open"
                check(raw["own_rmse"], scores[model]["macro_rmse"], case)
                check(centered["own_rmse"], scores[model]["residual_macro_rmse"], case)
                swap_cases[name] = {"raw": raw, "centered": centered}
            receipt[tag] = {"clones": n, "scores": scores, "swaps": swap_cases}
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("larry", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.result_dir, args.larry), indent=2, allow_nan=False))
