"""Independently score saved predictions against the frozen LARRY input matrices."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from baselines import fit_predict


TAGS = ("historical", "oof0", "oof1", "oof2", "oof3")
BASELINES = (
    "zero", "paired_train_mean", "paired_direct_ridge", "all_arm_direct_ridge",
    "direct_rbf_ridge", "independent_two_step_ridge", "direct_mid_supervised", "direct_selected",
)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def close(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7, err_msg=label)


def exact(actual, expected, label):
    np.testing.assert_array_equal(actual, expected, err_msg=label)


def rmse(error):
    error = np.asarray(error, dtype=np.float64)
    return np.linalg.norm(error, axis=-1) / np.sqrt(error.shape[-1])


def arm_difference(values):
    return values[:, 0] - values[:, 1]


def score(prediction, truth):
    if not len(truth):
        return dict(rmse=None, centered=None, objective=None, centered_skill=None)
    error = np.asarray(prediction, dtype=np.float64) - truth
    residual = error - np.mean(error, axis=0)
    truth_residual = truth - np.mean(truth, axis=0)
    residual_mse = float(np.mean(residual**2))
    truth_mse = float(np.mean(truth_residual**2))
    macro = float(rmse(error).mean())
    centered = float(np.sqrt(residual_mse))
    return {
        "rmse": macro,
        "centered": centered,
        "objective": 0.5 * (macro + centered),
        "centered_skill": 1.0 - residual_mse / truth_mse if truth_mse else None,
    }


def compare_score(independent, reported, label):
    for metric in ("rmse", "centered", "objective"):
        if independent[metric] is None:
            exact(reported[metric], None, label + " " + metric)
        else:
            close(independent[metric], reported[metric], label + " " + metric)


def swaps(predictions, truth, own, label):
    count, genes = truth.shape
    exact(predictions.shape, (count, count, genes), label + " shape")
    idx = np.arange(count)
    close(predictions[idx, idx], own, label + " diagonal")
    costs = rmse(predictions - truth[:, None, :])
    if count < 2:
        return dict(own=float(costs.diagonal().mean()) if count else None,
                    wrong=None, own_minus_wrong=None, improved=None)
    wrong = costs[~np.eye(count, dtype=bool)].reshape(count, count - 1).mean(axis=1)
    lineage_effect = costs.diagonal() - wrong
    return dict(own=float(costs.diagonal().mean()), wrong=float(wrong.mean()),
                own_minus_wrong=float(lineage_effect.mean()), improved=int(np.sum(lineage_effect < 0)))


def validate_panel(panel):
    count = panel["count"]
    expression = panel["x"]
    exact(expression.shape[:2], count.shape, "panel window count")
    exact(expression.shape[2], 128, "fixed scoring panel width")
    exact(count.shape[1], 5, "D2, dual D4 and dual D6 window order")
    exact(panel["arms"], ["G-csf", "M-csf"], "arm order")
    exact(len(np.unique(panel["clone"])), len(expression), "unique clone IDs")
    exact(len(np.unique(panel["gene_idx"])), 128, "unique gene indices")
    if np.any(count < 0) or not np.isfinite(expression).all():
        raise ValueError("Panel contains invalid counts or RNA values")
    return (count[:, [0, 3, 4]] > 0).all(axis=1), (count > 0).all(axis=1)


def check_fold(panel, saved, reported, tag):
    paired, complete = validate_panel(panel)
    x = panel["x"]
    rows = saved["row"]
    train, dev = saved["train"], saved["dev"]
    full = saved["full"]
    exact(rows, np.unique(rows), tag + " ordered unique rows")
    if not np.issubdtype(rows.dtype, np.integer) or np.any((rows < 0) | (rows >= len(x))):
        raise ValueError(tag + " evaluation index is outside the panel")
    exact(train.shape, paired.shape, tag + " train mask length")
    exact(dev.shape, paired.shape, tag + " dev mask length")
    exact(train.dtype, np.dtype(bool), tag + " bool train mask")
    exact(dev.dtype, np.dtype(bool), tag + " bool dev mask")
    exact(full.dtype, np.dtype(bool), tag + " bool complete mask")
    if np.any(train & dev) or np.any((train | dev)[rows]) or not np.all(paired[rows]):
        raise ValueError(tag + " has overlapping roles or an unpaired evaluation row")
    if tag == "historical":
        exact(train, panel["split"] == "train", tag + " historical train")
        exact(dev, panel["split"] == "dev", tag + " historical dev")
        exact(rows, np.flatnonzero((panel["split"] == "test") & paired), tag + " historical test")
    exact(full, complete[rows], tag + " complete mask")
    exact(saved["complete_positions"], np.flatnonzero(full), tag + " complete positions")

    endpoints = np.asarray(x[rows, 3:5], dtype=np.float64)
    paired_truth = arm_difference(endpoints)
    exact(saved["truth"].shape, paired_truth.shape, tag + " truth shape")
    exact(saved["pred"].shape, paired_truth.shape, tag + " prediction shape")
    close(saved["truth"], paired_truth, tag + " D6 branch truth")
    exact(saved["arms"].shape, endpoints.shape, tag + " predicted D6 shape")
    close(arm_difference(saved["arms"]), saved["pred"], tag + " branch contrast from both D6 arms")
    exact(saved["mid"].shape, endpoints.shape, tag + " predicted D4 shape")
    exact(saved["restart"].shape, paired_truth[full].shape, tag + " restart shape")
    for name in ("pred", "arms", "mid", "swap", "anchor_swap", "restart", "restart_swap"):
        if not np.isfinite(saved[name]).all():
            raise ValueError(tag + " non-finite " + name)
    for swap_name, own_name in (("swap", "pred"), ("restart_swap", "restart")):
        expected = np.broadcast_to(saved[own_name][None, :, :], saved[swap_name].shape)
        close(saved[swap_name], expected, tag + " entire midpoint carries donor prediction")

    all_delta = arm_difference(x[:, 3:5])
    expected_mean = np.broadcast_to(all_delta[train & paired].mean(axis=0), paired_truth.shape)
    close(saved["base_zero"], np.zeros_like(paired_truth), tag + " zero baseline")
    close(saved["base_paired_train_mean"], expected_mean, tag + " paired mean from training clones")
    evaluation = np.zeros(len(x), dtype=bool)
    evaluation[rows] = True
    recomputed = fit_predict(x, panel["count"], train, dev, evaluation)
    for name in BASELINES:
        exact(saved["base_" + name].shape, paired_truth.shape, tag + " " + name + " shape")
        close(saved["base_" + name], recomputed[name], tag + " refit " + name)
        if not np.isfinite(saved["base_" + name]).all():
            raise ValueError(tag + " non-finite " + name)

    methods = {"open": saved["pred"], "initial": saved["initial"],
               **{name: saved["base_" + name] for name in BASELINES}}
    paired_scores = {name: score(prediction, paired_truth) for name, prediction in methods.items()}
    for name, metrics in paired_scores.items():
        compare_score(metrics, reported["models"][name], f"{tag} {name}")
    full_scores = {name: score(prediction[full], paired_truth[full]) for name, prediction in methods.items()}
    full_scores["restart"] = score(saved["restart"], paired_truth[full])
    full_scores["initial_restart"] = score(saved["initial_restart"], paired_truth[full])
    for name, metrics in full_scores.items():
        compare_score(metrics, reported["complete_models"][name], f"{tag} complete {name}")
    for name in ("initial", "reencoded", "initial_reencoded", "restart", "initial_restart"):
        close(arm_difference(saved[name + "_arms"]), saved[name], tag + " " + name + " from arms")
    reencoded = score(saved["reencoded"], paired_truth)
    compare_score(reencoded, reported["reencoded"], tag + " reencoded RNA")
    d4 = np.asarray(x[rows[full], 1:3], dtype=np.float64)
    d4_rmse = float(rmse(saved["mid"][full] - d4).mean()) if np.any(full) else None
    d6_rmse = rmse(saved["arms"] - endpoints).mean(axis=0)
    if d4_rmse is None:
        exact(reported["d4_arms_rmse"], None, tag + " no D4 evaluation")
    else:
        close(d4_rmse, reported["d4_arms_rmse"], tag + " D4 arms RMSE")
    close(d6_rmse, reported["d6_arm_rmse"], tag + " D6 arms RMSE")
    exact(len(rows), reported["evaluation_clones"], tag + " scored paired clone count")
    exact(full.sum(), reported["complete_clones"], tag + " scored complete clone count")
    return dict(
        paired=int(len(rows)), complete=int(full.sum()),
        paired_scores=paired_scores, complete_scores=full_scores, reencoded=reencoded,
        d6_arm_rmse=d6_rmse.tolist(), d4_arms_rmse=d4_rmse,
        d4_contrast_rmse=float(rmse(arm_difference(saved["mid"][full]) - arm_difference(d4)).mean())
        if np.any(full) else None,
        swaps={
            "whole": swaps(saved["swap"], paired_truth, saved["pred"], tag + " whole swap"),
            "anchored": swaps(saved["anchor_swap"], paired_truth, saved["pred"], tag + " anchored swap"),
            "restart": swaps(saved["restart_swap"], paired_truth[full], saved["restart"], tag + " restart swap"),
        },
        initial_swaps={
            "whole": swaps(saved["initial_swap"], paired_truth, saved["initial"], tag + " initial whole swap"),
            "anchored": swaps(saved["initial_anchor_swap"], paired_truth, saved["initial"],
                              tag + " initial anchored swap"),
            "restart": swaps(saved["initial_restart_swap"], paired_truth[full], saved["initial_restart"],
                             tag + " initial restart swap"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    old = load(args.historical)
    panel = load(args.panel)
    paths = {tag: args.out / f"{tag}.npz" for tag in TAGS}
    archives = {tag: load(path) for tag, path in paths.items()}
    exact(panel["clone"], old["clone"], "unchanged clone row order")
    exact(panel["count"], old["count"], "unchanged observation counts")
    exact(panel["split"], old["split"], "unchanged historical split metadata")
    _, old_col, new_col = np.intersect1d(old["gene_idx"], panel["gene_idx"], return_indices=True)
    exact(old["gene"][old_col], panel["gene"][new_col], "matching gene IDs for shared indices")
    close(old["x"][:, :, old_col], panel["x"][:, :, new_col], "shared gene values in old and fresh panels")
    score_path = args.out / "scores.json"
    reported = json.loads(score_path.read_bytes())["panels"]
    independent = {tag: check_fold(old if tag == "historical" else panel, archives[tag], reported[tag], tag)
                   for tag in TAGS}
    fold_tags = TAGS[1:]
    fold_rows = np.concatenate([archives[tag]["row"] for tag in fold_tags])
    paired, complete = validate_panel(panel)
    exact(np.sort(fold_rows), np.flatnonzero(paired), "one OOF prediction for every paired clone")
    strata = []
    for tag, following in zip(fold_tags, fold_tags[1:] + fold_tags[:1], strict=True):
        saved = archives[tag]
        dev = np.zeros(len(paired), dtype=bool)
        dev[archives[following]["row"]] = True
        expected_train = ~dev
        expected_train[saved["row"]] = False
        exact(saved["dev"], dev, tag + " next fold as development")
        exact(saved["train"], expected_train, tag + " remaining folds and unpaired clones as training")
        strata.append([int(complete[saved["row"]].sum()), int((~complete[saved["row"]]).sum())])
    if np.any(np.ptp(strata, axis=0) > 1):
        raise ValueError("OOF test folds are not balanced by complete and incomplete coverage")
    split_receipt = json.loads((args.out / "splits.json").read_bytes())
    for status in (complete, ~complete):
        strata_rows = np.flatnonzero(paired & status)
        hashes = [hashlib.sha256(f"{split_receipt['fold_hash_prefix']}{panel['clone'][row]}".encode()).digest()
                  for row in strata_rows]
        ordered = [row for _, row in sorted(zip(hashes, strata_rows, strict=True))]
        for fold, tag in enumerate(fold_tags):
            actual = archives[tag]["row"]
            exact(actual[status[actual]], sorted(ordered[fold::len(fold_tags)]), tag + " fixed clone hash split")
    receipts = {tag: hashlib.sha256(path.read_bytes()).hexdigest() for tag, path in paths.items()}
    result = {
        "hashes": receipts,
        "scores_sha256": hashlib.sha256(score_path.read_bytes()).hexdigest(),
        "historical_panel_sha256": hashlib.sha256(args.historical.read_bytes()).hexdigest(),
        "oof_panel_sha256": hashlib.sha256(args.panel.read_bytes()).hexdigest(),
        "shared_panel_genes": len(old_col),
        "independent_scores": independent,
    }
    (args.out / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"verified_folds": len(independent), "oof_clones": len(fold_rows)}))


if __name__ == "__main__":
    main()
