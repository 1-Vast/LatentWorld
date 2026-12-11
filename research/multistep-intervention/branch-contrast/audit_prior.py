"""Recompute published A375 branch scores and restart changes from saved arrays."""

import json
from pathlib import Path

import numpy as np


RESEARCH = Path(__file__).resolve().parents[2]


def rms(values):
    return np.sqrt(np.mean(np.square(values), axis=-1))


def contrast(arms):
    return arms[..., 1, :] - arms[..., 0, :]


def branch_metrics(arms, target):
    delta = contrast(arms)
    observed = contrast(target)
    orientation = np.mean(delta * observed, axis=-1) / (rms(delta) * rms(observed))
    return {
        "endpoint_rmse": rms(arms - target).mean(axis=(0, 1)).tolist(),
        "branch_rmse": float(rms(delta - observed).mean()),
        "branch_rms": float(rms(delta).mean()),
        "branch_cosine": float(orientation.mean()),
    }


def restart_change(open_arms, restart_arms):
    correction = restart_arms - open_arms
    return {
        "arm_mean_change_rms": float(rms(correction.mean(axis=-2)).mean()),
        "branch_change_rms": float(rms(contrast(correction)).mean()),
        "branch_change_largest_coordinate": float(np.max(np.abs(contrast(correction)))),
    }


def raw_pca():
    directory = RESEARCH / "2026-12-01-server-rollout/dynamics/results"
    receipt = json.loads((directory / "gse306207_scores.json").read_text(encoding="utf-8"))
    output = {}
    with np.load(directory / receipt["prediction_file"], allow_pickle=False) as saved:
        for fold, metadata in receipt["folds"].items():
            observed = saved[f"{fold}_measured"][1:]
            open_arms = saved[f"{fold}_pca_successor"][1:]
            restart = saved[f"{fold}_measured_restart"][1:]
            other = saved[f"{fold}_same_path_training_endpoint"][1:]
            train_source = saved[f"{fold}_train"][[0, 1, 1]]
            path_design = np.column_stack((np.ones(3), np.eye(3)))
            residual = train_source - path_design @ np.linalg.pinv(path_design) @ train_source
            rank = int(np.linalg.matrix_rank(residual, tol=1e-10))
            assert rank == metadata["conditioned_state_residual_rank"] == 0
            np.testing.assert_allclose(contrast(open_arms), contrast(restart), atol=5e-14, rtol=0)
            for name, prediction in (("pca_successor", open_arms), ("measured_restart", restart),
                                     ("same_path_training_endpoint", other)):
                np.testing.assert_allclose(rms(contrast(prediction) - contrast(observed)),
                                           metadata["scores"][name]["branch_delta"], atol=1e-14, rtol=0)
            output[fold] = {
                "conditioned_state_residual_rank": rank,
                "observed_branch_rms": float(rms(contrast(observed))),
                "open_branch_rmse": float(rms(contrast(open_arms) - contrast(observed))),
                "restart_branch_rmse": float(rms(contrast(restart) - contrast(observed))),
                "other_number_branch_rmse": float(rms(contrast(other) - contrast(observed))),
                "other_number_branch_correlation": float(np.corrcoef(contrast(other), contrast(observed))[0, 1]),
                **restart_change(open_arms, restart),
            }
    return output


def staged_drug_and_bridge():
    directory = RESEARCH / "2026-12-02-staged-world"
    output = {}
    with np.load(directory / "drug/sequence-calibrated.npz", allow_pickle=False) as saved:
        target = saved["y"].astype(float)
        output["observed_branch_rms"] = float(rms(contrast(target)).mean())
        metadata = json.loads((directory / "drug/calibration.json").read_text(encoding="utf-8"))
        output["drug"] = {}
        for name in ("transfer_direct", "transfer_open", "transfer_restart", "other_measured_total_displacement"):
            metrics = branch_metrics(saved[name], target)
            reference = metadata["sequence"]["scores"][name]
            np.testing.assert_allclose(metrics["endpoint_rmse"], [reference["withdraw"], reference["sequential"]],
                                       atol=1e-7, rtol=0)
            np.testing.assert_allclose(metrics["branch_rmse"], reference["branch_difference"], atol=1e-7, rtol=0)
            output["drug"][name] = metrics
        output["drug"]["restart_change"] = restart_change(saved["transfer_open"], saved["transfer_restart"])
    with np.load(directory / "bridge/predictions.npz", allow_pickle=False) as saved:
        target = saved["sequence_truth"].astype(float)
        metadata = json.loads((directory / "bridge/scores.json").read_text(encoding="utf-8"))
        output["bridge"] = {}
        for codec in ("random", "P02", "P07"):
            for inherited in ("0", "1"):
                key = codec + inherited
                scores = {}
                for mode in ("direct", "calibrated", "restart"):
                    metrics = branch_metrics(saved[f"{key}_{mode}"], target)
                    reference = metadata["stats"][codec][inherited]["seq"][mode]
                    np.testing.assert_allclose(metrics["endpoint_rmse"], reference["arms"], atol=1e-7, rtol=0)
                    np.testing.assert_allclose(metrics["branch_rmse"], reference["contrast"], atol=1e-7, rtol=0)
                    scores[mode] = metrics
                scores["restart_change"] = restart_change(saved[f"{key}_calibrated"], saved[f"{key}_restart"])
                output["bridge"][key] = scores
    return output


if __name__ == "__main__":
    output = {"raw_pca": raw_pca(), "staged_world": staged_drug_and_bridge()}
    print(json.dumps(output, indent=2, allow_nan=False))
