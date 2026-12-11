"""Cross-read audit of a fixed two-dimensional functional basis on unseen CHLA-9 trios."""

import argparse
import hashlib
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np

from shift import center, encode_horizon, partition, prepare_basis


TECH = np.array(list(permutations(range(3), 2)))
PAIRS = np.array(list(combinations(range(3), 2)))
RANDOM_SEED = 4817
RANDOM_BASES = 32


def lineage_contrasts(values):
    # Axis 0 is the technical read, 1 the held lineage and 2 the stage.
    return values[:, PAIRS[:, 0]] - values[:, PAIRS[:, 1]]


def double_contrast_risk(prediction, target):
    # Both arrays contain lineage differences. Average all distinct drug-pair
    # differences without enumerating them. The test read retains its noise.
    width = target.shape[-1]
    error = center(prediction - target)
    return (2 * width / (width - 1)) * np.mean(error**2, axis=-1)


def target_heads(training_coordinates, targets):
    # Set the penalty once for both ranks. The leading fitted PCA coordinate
    # is orthogonal to the second on training rows, so its coefficient is fixed.
    q = training_coordinates.reshape(-1, 2)
    y = targets.reshape(len(q), -1)
    gram = q.T @ q
    penalty = max(float(np.trace(gram) / len(q)), 1e-10)
    return [np.linalg.solve(gram[:r, :r] + penalty * np.eye(r), q[:, :r].T @ y)
            for r in (1, 2)]


def evaluate_basis(basis, train_source, train_reserved, views, truths):
    reserved_heads = target_heads(train_source @ basis, train_reserved)
    heads = {
        "basis_drugs": [basis[:, :r].T for r in (1, 2)],
        "reserved_drugs": reserved_heads,
    }
    results = {}
    for source, measured in views.items():
        coordinates = measured @ basis
        for menu, target in truths.items():
            losses = [double_contrast_risk(0, target)]
            for r, head in enumerate(heads[menu], 1):
                losses.append(double_contrast_risk(coordinates[..., :r] @ head, target))
            results[source + "_" + menu] = np.stack(losses)
    return results, reserved_heads


def origin_predictions(rna, train, held, source):
    centered = rna - rna[train].mean(0)
    scale = np.maximum(np.sqrt((centered[train]**2).mean((0, 1))), 0.3)
    x = centered / scale
    # Encoding is linear in the target. Projecting these individual-horizon
    # predictions later is identical to fitting the same ridge on coordinates.
    return np.stack([x[held, 0] @ encode_horizon(x[train], source, h)
                     for h in (1, 2, 3)], axis=1)


def summarize(risk, physical_pairs, ids, stages, folds):
    # [fold, rank, ordered disjoint reads, lineage pair, stage]
    mean = risk.mean(axis=(0, 2, 3))
    gain = risk[:, 1] - risk[:, 2]
    by_read = gain.mean(axis=(0, 2))
    by_trio_read = gain.mean(axis=2)
    # Each unordered pair contributes equally to its two actual lineages.
    by_lineage = {g: gain.transpose(0, 2, 1, 3)[(physical_pairs == i).any(-1)].mean((0, 1))
                  for i, g in enumerate(ids)}
    return {
        "overall_rank_0_1_2_rmse": np.sqrt(mean.mean(-1)),
        "overall_rank2_mse_gain_over_rank1": gain.mean(),
        "by_stage": {s: {
            "rank_0_1_2_rmse": np.sqrt(mean[:, k]),
            "rank2_mse_gain_over_rank1": gain[..., k].mean(),
            "rank_1_2_fraction_of_test_mse_reduced_vs_rank0":
                (1 - mean[1:, k] / mean[0, k]) if mean[0, k] > 0 else None,
            "ordered_read_mean_gain_range": [by_read[:, k].min(), by_read[:, k].max()],
            "positive_mean_gain_trios": int((by_trio_read[..., k].mean(1) > 0).sum()),
            "positive_gain_on_all_six_read_pairs_trios": int((by_trio_read[..., k].min(1) > 0).sum()),
            "gain_by_lineage": {g: v[k] for g, v in by_lineage.items()},
            "gain_by_test_trio": {",".join(ids[te]): v.mean()
                                  for te, v in zip(folds, by_trio_read[..., k])},
        } for k, s in enumerate(stages)},
    }


def plane_diagnostics(measured, basis):
    # Two independent lineage differences exist in a trio. Oriented triangle
    # area vanishes if either coordinate (or any shared linear combination)
    # suffices for all three held cultures at the given stage.
    q = measured @ basis
    sides = np.stack((q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=-2)
    determinant = np.linalg.det(sides)
    dif = lineage_contrasts(q)
    left, right = TECH.T
    cross_energy = (dif[left] * dif[right]).mean(1)
    cross_area = determinant[left] * determinant[right]
    return cross_energy, cross_area


def run(panel, output):
    with np.load(panel, allow_pickle=False) as data:
        rna, reps, drugs, ids, stages = (data[key] for key in
                                         ("rna", "replicates", "actions", "lineages", "stages"))
    rna = np.asarray(rna, dtype=np.float64)
    reps = np.asarray(reps, dtype=np.float64)
    if reps.shape != (6, 3, 48, 3) or rna.shape[:2] != (6, 4):
        raise ValueError("Expected the registered six-lineage, three-stage CHLA-9 panel")
    if len(set(ids)) != 6 or len(set(drugs)) != 48 or len(set(stages)) != 3:
        raise ValueError("Expected unique identities on all lineage and drug axes")
    if not np.isfinite(rna).all() or not np.isfinite(reps).all():
        raise ValueError("Incomplete CHLA-9 measurements")
    used, reserved, _ = partition(drugs)
    folds = np.array(list(combinations(range(len(ids)), 3)))
    actual_pairs = folds[:, PAIRS]
    rng = np.random.default_rng(RANDOM_SEED)
    # Uniform nested directions in the menu-centered eligible-drug space.
    random_bases = [np.linalg.qr(center(rng.normal(size=(2, len(used)))).T)[0]
                    for _ in range(RANDOM_BASES)]
    stored = {}
    energies, areas, bases, spectra, heads1, heads2 = [], [], [], [], [], []
    left, right = TECH.T
    for held in folds:
        train = np.setdiff1d(np.arange(len(ids)), held)
        train_mean_reads = reps[train].mean(-1)
        stage_mean = train_mean_reads.mean(0)
        residual = train_mean_reads - stage_mean
        train_source = center(residual[..., used])
        train_reserved = center(residual[..., reserved])
        basis, singular = prepare_basis(train_source.reshape(-1, len(used)), 2)
        if singular[1] <= 1e-10 * singular[0] or singular[0] <= 1e-12:
            raise ValueError("The two training directions are not identifiable in this fold")
        measured = reps[held].transpose(3, 0, 1, 2) - stage_mean
        source = center(measured[..., used])
        origin = origin_predictions(rna, train, held, train_source)
        views = {
            "sister_read": lineage_contrasts(source)[left],
            "origin_rna": np.broadcast_to(lineage_contrasts(origin[None]),
                                          (len(TECH), len(PAIRS), len(stages), len(used))),
        }
        truths = {"basis_drugs": lineage_contrasts(measured[..., used])[right],
                  "reserved_drugs": lineage_contrasts(measured[..., reserved])[right]}
        learned, heads = evaluate_basis(basis, train_source, train_reserved, views, truths)
        # The same leading coefficient is used under both learned ranks.
        np.testing.assert_allclose(heads[0], heads[1][:1], atol=1e-11, rtol=1e-10)
        for key, losses in learned.items():
            stored.setdefault("learned_" + key, []).append(losses)
        random_sum = {key: np.zeros_like(losses) for key, losses in learned.items()}
        for ref in random_bases:
            random, _ = evaluate_basis(ref, train_source, train_reserved, views, truths)
            for key, losses in random.items():
                random_sum[key] += losses
        for key, sums in random_sum.items():
            stored.setdefault("random_" + key, []).append(sums / RANDOM_BASES)
        energy, area = plane_diagnostics(source, basis)
        energies.append(energy)
        areas.append(area)
        bases.append(basis)
        spectra.append(singular)
        heads1.append(heads[0])
        heads2.append(heads[1])

    risks = {key: np.stack(value) for key, value in stored.items()}
    energies, areas = np.stack(energies), np.stack(areas)
    direct_plane = risks["learned_sister_read_basis_drugs"]
    plane = {}
    for k, stage in enumerate(stages):
        energy = energies[:, :, k].mean((0, 1))
        mse = direct_plane[..., k].mean((0, 2, 3))
        plane[stage] = {
            "signed_cross_read_energy_along_axis_1_2": energy,
            "axis2_share_of_positive_total_cross_read_energy":
                float(energy[1] / energy.sum()) if energy.sum() > 0 else None,
            "expected_cross_read_energy_in_random_direction_within_plane": 0.5 * energy.sum(),
            "expected_noise_inclusive_mse_random_rank1_within_plane": 0.5 * (mse[0] + mse[2]),
            "mean_signed_cross_read_squared_parallelogram_area": areas[:, :, k].mean(),
            "positive_area_product_all_read_pairs_trios": int((areas[:, :, k].min(1) > 0).sum()),
            "mean_area_product_by_test_trio":
                {",".join(ids[te]): a.mean() for te, a in zip(folds, areas[:, :, k])},
        }
    summary = {
        "panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest(), "stages": stages,
        "lineages": ids, "tested_trios": len(folds), "technical_pairs_zero_based": TECH,
        "basis_drugs": drugs[used], "reserved_drugs": drugs[reserved],
        "random_orthonormal_bases": RANDOM_BASES, "random_seed": RANDOM_SEED,
        "interpretation": [
            "Each split fits one basis on three complete training lineages, pooling the three stage-centered training menus.",
            "Sister-read coordinates use only basis drugs at the same stage. A different technical read scores both menus.",
            "Origin RNA uses only starting RNA and separate horizon encoders. The direct estimates do not test recursive transport.",
            "Reserved-drug slopes are calibrated on training lineages. No reserved drug determines a basis.",
            "Rank-zero predicts a common lineage response. Risk is the full observed squared lineage-by-drug double contrast.",
            "Random comparisons average the risks of 32 maps. The 1/2 benchmark applies only to uniform directions within the learned plane.",
            "Positive cross-read area products describe noncollinearity in this plane. Shared normalization can correlate assays.",
            "Stages and overlapping trios are descriptive. All six lineages came from the same parent.",
        ],
        "noise_inclusive_test_scores": {
            key: summarize(value, actual_pairs, ids, stages, folds) for key, value in risks.items()
        },
        "same_stage_measured_plane": plane,
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    array_file = output.with_suffix(".npz")
    np.savez_compressed(array_file, folds=folds, physical_pairs=actual_pairs, tech_pairs=TECH,
                        basis_drugs=used, reserved_drugs=reserved, learned_bases=bases, singular_values=spectra,
                        reserved_heads_rank1=heads1, reserved_heads_rank2=heads2, random_bases=random_bases,
                        cross_energy=energies, cross_area=areas, **risks)
    summary["detailed_arrays"] = array_file.name
    output.write_text(json.dumps(summary, indent=2, default=lambda a: a.tolist(),
                                 allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    run(args.panel, args.output_json)
