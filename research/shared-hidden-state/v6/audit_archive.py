"""Independently audit the supplied prediction archive; requires Python + NumPy.

No training code, pickle, model weights, or network access is used.
Usage:
    python audit_archive.py predictions-and-weights.zip --output audit_metrics.json
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


def moments(x):
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=-2, keepdims=True)
    centered = x - mean
    return mean, np.swapaxes(centered, -1, -2) @ centered / x.shape[-2]


def root(covariance, inverse=False):
    values, vectors = np.linalg.eigh(covariance)
    if inverse and np.any(values <= 0):
        raise ValueError("A source covariance is not positive definite")
    scales = 1 / np.sqrt(values) if inverse else np.sqrt(np.maximum(values, 0))
    return (vectors * scales[..., None, :]) @ np.swapaxes(vectors, -1, -2)


def whiten(cloud):
    mean, covariance = moments(cloud)
    return (cloud - mean) @ root(covariance, inverse=True)


def sliced_rmse(left, right, directions):
    delta = np.sort(left @ directions, axis=1) - np.sort(right @ directions, axis=1)
    return np.sqrt(np.mean(delta ** 2, axis=(1, 2)))


def describe(values):
    return {"mean": float(np.mean(values)), "max": float(np.max(values))}


def recolor_swap(cloud, schedule):
    mean, covariance = moments(cloud)
    swapped = cloud.copy()
    valid = np.zeros(len(cloud), dtype=bool)
    for clock in np.unique(schedule, axis=0):
        ids = np.flatnonzero(np.all(schedule == clock, axis=1))
        if len(ids) > 1:
            swapped[ids] = (whiten(cloud[np.roll(ids, 1)]) @ root(covariance[ids])
                            + mean[ids]).astype(cloud.dtype)
            valid[ids] = True
    return swapped, valid


def audit(path):
    checked = 0
    maximum = 0.0
    summary = {"archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "numpy_version": np.__version__, "cohorts": {}}
    with zipfile.ZipFile(path) as archive:
        result = json.loads(archive.read("results.json"))

        def load(name):
            with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as arrays:
                return {key: arrays[key] for key in arrays.files}

        for cohort, seeds in result["cohorts"].items():
            truth = load(cohort + "/truth.npz")
            groups, schedule = truth["groups"], truth["schedule"]
            directions = truth["dirs"].astype(np.float64)
            real_mid = truth["clouds"][:, 1]
            real_swap, real_valid = recolor_swap(real_mid, schedule)
            n, d = real_mid.shape[-2:]
            # The template seed and float32 conversion are documented in study.py.
            template = np.random.default_rng(772).normal(size=(1, n, d)).astype(np.float32)
            white = whiten(template)
            cs = {"n_windows": len(groups), "group_counts": {
                      str(g): int(np.sum(groups == g)) for g in np.unique(groups)},
                  "unique_schedules": np.unique(schedule, axis=0).tolist(),
                  "real_middle_shape_swap_input": describe(sliced_rmse(
                      real_mid[real_valid], real_swap[real_valid], directions)),
                  "seeds": {}, "average_scores": {}, "group_effects": {}}
            summary["cohorts"][cohort] = cs
            for seed, variants in seeds.items():
                ss = {"scores": {}, "shape_sensitivity": {}}
                cs["seeds"][seed] = ss
                for variant, record in variants.items():
                    pred = load(f"{cohort}/{seed}-{variant}.npz")
                    ss["scores"][variant] = {}
                    for key, stored in record["scores"].items():
                        target = truth["clouds"][:, 1 if key == "mid" else 2]
                        predicted = pred["end" if key == "end_swap_subset" else key]
                        errors = sliced_rmse(predicted, target, directions)
                        mask = (pred["swap_valid"] if key in ("swapped_shape", "end_swap_subset")
                                else np.ones(len(groups), dtype=bool))
                        assert int(mask.sum()) == stored["n"]
                        grouped = {str(g): float(errors[mask & (groups == g)].mean())
                                   for g in np.unique(groups[mask])}
                        assert grouped.keys() == stored["groups"].keys()
                        macro = float(np.mean(list(grouped.values()))) if grouped else None
                        pairs = [(value, stored["groups"][g]) for g, value in grouped.items()]
                        if pairs:
                            pairs.append((macro, stored["macro"]))
                            maximum = max(maximum, *(abs(a-b) for a, b in pairs))
                        checked += len(pairs)
                        ss["scores"][variant][key] = {"macro": macro, "groups": grouped}
                    if variant != "cloud":
                        continue
                    mid = pred["mid"]
                    mean, covariance = moments(mid)
                    swapped, valid = recolor_swap(mid, schedule)
                    assert np.array_equal(valid, pred["swap_valid"])
                    gaussian = (white @ root(covariance) + mean).astype(mid.dtype)
                    for key, alternative in (("swapped_shape", swapped), ("gaussian_mid", gaussian)):
                        mask = valid if key == "swapped_shape" else np.ones(len(mid), dtype=bool)
                        input_change = sliced_rmse(mid[mask], alternative[mask], directions)
                        output_change = sliced_rmse(pred["end"][mask], pred[key][mask], directions)
                        alt_mean, alt_cov = moments(alternative)
                        ss["shape_sensitivity"][key] = {
                            "input": describe(input_change), "output": describe(output_change),
                            "output_input_mean_ratio": float(output_change.mean()/input_change.mean()),
                            "mean_residual_max": float(np.max(np.abs(alt_mean - mean))),
                            "covariance_residual_max": float(np.max(np.abs(alt_cov - covariance)))}
            first = next(iter(cs["seeds"].values()))["scores"]
            for variant, score_keys in first.items():
                cs["average_scores"][variant] = {
                    key: float(np.mean([s["scores"][variant][key]["macro"] for s in cs["seeds"].values()]))
                    for key in score_keys}
            comparisons = {
                "covariance_minus_diagonal": (("covariance", "end"), ("diagonal", "end")),
                "cloud_minus_covariance": (("cloud", "end"), ("covariance", "end")),
                "cloud_minus_direct": (("cloud", "end"), ("direct", "end")),
                "restart_minus_rollout": (("cloud", "restart"), ("cloud", "end"))}
            for label, (left, right) in comparisons.items():
                cs["group_effects"][label] = {}
                for g in np.unique(groups):
                    changes = [s["scores"][left[0]][left[1]]["groups"][str(g)]
                               - s["scores"][right[0]][right[1]]["groups"][str(g)]
                               for s in cs["seeds"].values()]
                    cs["group_effects"][label][str(g)] = {
                        "by_seed": changes, "mean": float(np.mean(changes))}
    assert checked == 336, checked
    assert maximum < 2e-6, maximum
    summary["scores_recomputed"] = checked
    summary["max_absolute_error"] = maximum
    summary["scope"] = ("Archived score and input-intervention audit only. No weights-to-predictions "
                        "reproduction, training rerun, raw-data provenance audit or biological independence claim.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("audit_metrics.json"))
    args = parser.parse_args()
    result = audit(args.archive)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"scores_recomputed": result["scores_recomputed"],
                      "max_absolute_error": result["max_absolute_error"],
                      "output": str(args.output.resolve())}, indent=2))
