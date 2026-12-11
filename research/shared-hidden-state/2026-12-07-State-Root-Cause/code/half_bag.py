"""Compare state corrections from disjoint source half-bags on frozen H1 edges."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

import numpy as np


HALF_SIZE = 32
DRAW_SEEDS = tuple(range(20))
FEATURE_SEED = 7
PCA_DIM = 16
TARGET_DF = 6


def phase_center(values, phases):
    centered = np.empty_like(values)
    for rows, train, weight in phases:
        centered[rows] = values[rows] - np.average(values[train], axis=0, weights=weight)
    return centered


def half_bags(clouds, embedded, source_ids, encode, keyed_seed, seed):
    anchors, features = {}, {}
    for pid in sorted(set(source_ids)):
        rng = np.random.default_rng(keyed_seed("R3-half-bag", seed, pid))
        halves = rng.choice(len(clouds[pid]), 2 * HALF_SIZE, replace=False).reshape(2, HALF_SIZE)
        anchors[pid] = clouds[pid][halves].mean(axis=1, dtype="f8")
        features[pid] = np.stack([encode(embedded[pid][half]) for half in halves])
    return (
        np.stack([anchors[pid] for pid in source_ids]).swapaxes(0, 1),
        np.stack([features[pid] for pid in source_ids]).swapaxes(0, 1),
    )


def evaluate_draw(anchors, features, outcome, mask, fit, phases, weights, weighted_ridge, mean_losses):
    feature_residuals = [phase_center(half, phases) for half in features]
    losses, fits = [], []
    for direction, anchor in enumerate(anchors):
        # Both arms predict this same target displacement from the same observed anchor.
        response = phase_center(outcome - anchor, phases)
        baseline = mean_losses(np.zeros_like(response), response, mask)
        arm_losses, arm_fits = [baseline], {}
        for arm, half in (("same_half", direction), ("other_half", 1 - direction)):
            design = feature_residuals[half]
            model = weighted_ridge(design[fit], response[fit], weights, TARGET_DF)
            if model is None:
                raise ValueError(f"{arm} has insufficient rank for {TARGET_DF} effective degrees of freedom")
            coefficient, penalty, rank, actual_df = model
            np.testing.assert_allclose(actual_df, TARGET_DF, rtol=0, atol=1e-8)
            arm_losses.append(mean_losses(design @ coefficient, response, mask))
            arm_fits[arm] = dict(ridge_penalty=penalty, effective_df=actual_df, rank=rank)
        losses.append(np.column_stack(arm_losses))
        fits.append(dict(anchor_half=direction, **arm_fits))
    return np.stack(losses), fits


def metrics(values, weight):
    common, same, other = map(float, np.average(values, axis=0, weights=weight))

    def arm(mse):
        return dict(
            mse=mse,
            rmse=mse**0.5,
            mse_gain_vs_common=common - mse,
            relative_mse_gain_vs_common=1 - mse / common if common > 0 else None,
            relative_rmse_gain_vs_common=1 - (mse / common)**0.5 if common > 0 else None,
        )

    return dict(
        common=arm(common),
        same_half=arm(same),
        other_half=arm(other),
        same_half_gain_minus_other_half_gain_mse=other - same,
    )


def summarize(rows, groups, losses, weight_fn):
    roles = np.asarray([r["role"] for r in rows])
    studies = np.asarray([r["background_id"] for r in rows])
    summary = {}
    for role in ("development", "historical_dev"):
        in_role = roles == role
        summary[role] = {}
        for study in ("all", *sorted(set(studies[in_role]))):
            use = in_role if study == "all" else in_role & (studies == study)
            if not use.any():
                continue
            weight = weight_fn(groups[use])
            errors = losses[:, :, use, :]
            per_draw = errors.mean(axis=1)
            paired_gain = per_draw[:, :, 2] - per_draw[:, :, 1]
            cultures = sorted(set(groups[use, 0]))
            by_culture = {}
            mean_losses = per_draw.mean(axis=0)
            for culture in cultures:
                keep = groups[use, 0] == culture
                by_culture[culture] = metrics(mean_losses[keep], weight_fn(groups[use][keep]))
            summary[role][study] = dict(
                edges=int(use.sum()),
                cultures=len(cultures),
                weighted=metrics(mean_losses, weight),
                by_anchor_half=[metrics(half, weight) for half in errors.mean(axis=0)],
                by_culture=by_culture,
                paired_gain_mse_by_draw=np.average(paired_gain, axis=1, weights=weight).tolist(),
            )
    return summary


def run(prior, state, out):
    sys.path.insert(0, str(prior / "code"))
    sys.path.insert(0, str(state / "code"))
    from matched_rollout import read, strict_rows, verify_file
    from prepare import digest, save
    import probe
    from state_audit import weighted_ridge

    evidence = prior / "evidence"
    manifest = evidence / "split_manifest.json"
    split_hash = read(evidence / "frozen_config.json")["split_sha256"]
    if digest(manifest) != split_hash:
        raise ValueError("Frozen split hash mismatch")
    paths = [evidence / role / "predictions.npz" for role in ("development-final", "historical-7")]
    archive = read(evidence / "artifacts.json")["files"]
    checked = {p.relative_to(prior).as_posix(): verify_file(p, evidence, archive, digest) for p in paths}
    _, _, all_rows, clouds, masks = probe.load(manifest, True)
    lookup = {row["edge_index"]: row for row in all_rows}
    with np.load(paths[0], allow_pickle=False) as development, np.load(paths[1], allow_pickle=False) as historical:
        selected = strict_rows(development, historical)
        legal_rows = [lookup[int(edge)] for edge in historical["edge"][selected]]
        for field, key in (("role", "role"), ("culture", "group_id"), ("trajectory", "trajectory_id")):
            np.testing.assert_array_equal(historical[field][selected], [r[key] for r in legal_rows])
        eligible = np.array([len(clouds[r["source_id"]]) >= 2 * HALF_SIZE for r in legal_rows], dtype=bool)
        rows = [r for r, keep in zip(legal_rows, eligible) if keep]
        mask = np.stack([masks[r["source_id"]] & masks[r["target_id"]] for r in rows])
        np.testing.assert_array_equal(historical["mask"][selected[eligible]], mask)
        means = {}
        for field, key in (("source", "source_id"), ("target", "target_id")):
            means[field] = np.stack([clouds[r[key]].mean(0, dtype="f8") for r in rows])
            np.testing.assert_array_equal(historical[field][selected[eligible]], means[field].astype("f4"))

    fit = np.array([r["role"] == "fit" for r in rows])
    groups = np.array([[r["group_id"], r["trajectory_id"]] for r in rows])
    indexed_phases = defaultdict(list)
    for index, row in enumerate(rows):
        indexed_phases[probe.time_key(row)].append(index)
    phases = []
    for key, indices in indexed_phases.items():
        train = [i for i in indices if fit[i]]
        if not train:
            raise ValueError(f"Frozen legal phase has no eligible fitting edge: {key}")
        phases.append((indices, train, probe.weights(groups[train])))

    train_ids = {r[key] for r, use in zip(rows, fit) if use for key in ("source_id", "target_id")}
    source_ids = [r["source_id"] for r in rows]
    pca_input = {pid: clouds[pid] for pid in train_ids | set(source_ids)}
    embedded, _ = probe.fit_projection(pca_input, masks, train_ids, PCA_DIM, None)
    encode = probe.fit_set_features(embedded, FEATURE_SEED)
    weights = probe.weights(groups[fit])
    fits, losses = [], []
    for seed in DRAW_SEEDS:
        anchors, features = half_bags(clouds, embedded, source_ids, encode, probe.keyed_seed, seed)
        errors, fit_receipt = evaluate_draw(anchors, features, means["target"], mask, fit, phases, weights,
                                            weighted_ridge, probe.mean_losses)
        losses.append(errors)
        fits.extend(dict(draw_seed=seed, **record) for record in fit_receipt)

    losses = np.stack(losses)
    out.mkdir(parents=True, exist_ok=True)
    csv_fields = [
        "draw_seed", "anchor_half", "role", "study", "culture", "trajectory", "component", "edge",
        "source_id", "target_id", "source_cells", "target_cells", "genes", "common_mse",
        "same_half_mse", "other_half_mse", "same_half_gain_minus_other_half_gain_mse",
    ]
    with (out / "per_edge.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(csv_fields)
        for seed, errors in zip(DRAW_SEEDS, losses):
            for direction, arm_errors in enumerate(errors):
                for row, observed, (common, same, other) in zip(rows, mask, arm_errors):
                    source, target = row["source_id"], row["target_id"]
                    writer.writerow([
                        seed, direction, row["role"], row["background_id"], row["group_id"], row["trajectory_id"],
                        row["component"], row["edge_index"], source, target, len(clouds[source]), len(clouds[target]),
                        observed.sum(), common, same, other, other - same,
                    ])
    save(out / "half_bag.json", dict(
        split_sha256=split_hash,
        prior_sha256=checked,
        script_sha256=digest(Path(__file__)),
        legal_edges_by_role=dict(Counter(r["role"] for r in legal_rows)),
        eligible_edges_by_role=dict(Counter(r["role"] for r in rows)),
        half_size=HALF_SIZE,
        partition_seeds=DRAW_SEEDS,
        anchor_halves=[0, 1],
        pca_dimensions=PCA_DIM,
        pca_fitting_populations=len(train_ids),
        set_feature_seed=FEATURE_SEED,
        ridge_effective_df=TARGET_DF,
        training_phases=[dict(key=key, fitting_edges=len(train))
                         for key, (_, train, _) in zip(indexed_phases, phases)],
        fits=fits,
        results=summarize(rows, groups, losses, probe.weights),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--state", type=Path, help="LW-STATE-002 root (defaults to lw_state_002 beside --prior)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    state = args.state or args.prior.parent / "lw_state_002"
    run(args.prior.resolve(), state.resolve(), args.out)
