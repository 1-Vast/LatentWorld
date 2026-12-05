"""Round 4: frozen linear forecasts with bounded attention to source cells."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


LOADER = Path(__file__).resolve().parents[1] / "r3_remote_20261201/temporal/run.py"
TRANSITIONS = ((1, 3), (0, 2), (0, 3))
WIDTH = 8
QUERY_COUNT = 4
QUERY_SEED = 20261201
ALPHA = 1.0
CAP_FRACTION = 0.25
CAP_SENSITIVITY = (0.05, 0.10)
PRACTICAL_GAIN = 0.05


def load_frozen_archive(path):
    spec = importlib.util.spec_from_file_location("cuomo_archive", LOADER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_archive(path)


def fit_coordinates(groups, cells):
    train = [g for g in groups if g["split"] == "train"]
    days = np.array([g["day"] for g in train])
    means = np.stack([cells[g["population"]].mean(0) for g in train])
    for day in np.unique(days):
        means[days == day] -= means[days == day].mean(0)
    _, _, vt = np.linalg.svd(means, full_matrices=False)
    basis = vt[:WIDTH].T.copy()
    # Fix each PC's sign before applying the fixed, signed attention queries.
    anchors = np.abs(basis).argmax(0)
    basis *= np.sign(basis[anchors, np.arange(WIDTH)])
    np.testing.assert_allclose(basis.T @ basis, np.eye(WIDTH), atol=1e-12)
    within = [cells[g["population"]] @ basis for g in train]
    variance = np.mean([block.var(0) for block in within], axis=0)
    scale = np.sqrt(variance).clip(min=0.05)
    rng = np.random.default_rng(QUERY_SEED)
    queries = np.linalg.qr(rng.normal(size=(WIDTH, QUERY_COUNT)), mode="reduced")[0]
    return basis, scale, queries


def population_features(source_cells, basis, scale, queries):
    current = source_cells.mean(0)
    tokens = (source_cells - current) @ basis / scale
    logits = tokens @ queries
    weights = np.exp(logits - logits.max(0))
    weights /= weights.sum(0)
    # This covariance feature is the derivative at zero of the tilted cell mean.
    attention = (weights.T @ tokens).ravel()
    projected_covariance = (logits.T @ tokens / len(tokens)).ravel()
    return current, attention, projected_covariance


def project_ball(points, radius):
    norm = np.linalg.norm(points, axis=1, keepdims=True)
    multiplier = np.minimum(1.0, radius / np.maximum(norm, 1e-14))
    return points * multiplier


def standardized(train, test):
    center = train.mean(0)
    scale = np.maximum(train.std(0), 0.05) * np.sqrt(train.shape[1])
    return (train - center) / scale, (test - center) / scale


def ridge(train, test, outcome):
    """Primal or dual ridge, with the same penalty in both forms."""
    center = outcome.mean(0)
    target = outcome - center
    if train.shape[1] <= len(train):
        coef = np.linalg.solve(train.T @ train + ALPHA * np.eye(train.shape[1]), train.T @ target)
        return train @ coef + center, test @ coef + center
    kernel = train @ train.T
    weights = np.linalg.solve(kernel + ALPHA * np.eye(len(train)), target)
    return kernel @ weights + center, test @ train.T @ weights + center


def forecast(source_train, source_test, target_train, basis, test_units):
    x_train, att_train, cov_train = source_train
    x_test, att_test, cov_test = source_test
    mean_train, mean_test = standardized(x_train, x_test)
    att_train, att_test = standardized(att_train, att_test)
    cov_train, cov_test = standardized(cov_train, cov_test)
    shifts = target_train - x_train
    reference_shift = shifts.mean(0)
    coordinates = (shifts - reference_shift) @ basis
    prior_train, prior_test = ridge(mean_train, mean_test, coordinates)
    residual_target = coordinates - prior_train
    fitted_attention, attention = ridge(att_train, att_test, residual_target)
    _, covariance = ridge(cov_train, cov_test, residual_target)
    _, joint = ridge(np.column_stack((mean_train, att_train)),
                     np.column_stack((mean_test, att_test)), coordinates)
    _, linear256 = ridge(mean_train, mean_test, shifts)
    reference = x_test + reference_shift
    prior = reference + prior_test @ basis.T
    typical_shift = float(np.median(np.linalg.norm(shifts, axis=1)))
    radius = CAP_FRACTION * typical_shift
    bounded = project_ball(attention, radius)
    zero = prior + project_ball(attention, 0.0) @ basis.T
    np.testing.assert_array_equal(zero, prior)
    norms = np.linalg.norm(bounded, axis=1)
    if norms.max() > radius + 1e-10:
        raise ValueError("Attention correction exceeds its frozen radius")
    order = np.arange(len(test_units))
    for unit in np.unique(test_units):
        indices = np.flatnonzero(test_units == unit)
        order[indices] = np.roll(indices, 1)
    predictions = {
        "persistence": x_test,
        "average_shift": reference,
        "full_linear": x_test + linear256,
        "frozen_linear": prior,
        "zero_radius": zero,
        "bounded_attention": prior + bounded @ basis.T,
        "unbounded_attention": prior + attention @ basis.T,
        "bounded_covariance": prior + project_ball(covariance, radius) @ basis.T,
        "joint_free": reference + joint @ basis.T,
        "permuted_bounded_attention": prior + bounded[order] @ basis.T,
    }
    raw_norms = np.linalg.norm(attention, axis=1)
    for fraction in CAP_SENSITIVITY:
        predictions[f"bounded_attention_{fraction:.2f}"] = (
            prior + project_ball(attention, fraction * typical_shift) @ basis.T)
    # Added after the primary cap was observed to be inactive. This alternative
    # scale is estimated from the fitted training corrections on each transition.
    diagnostic_radius = float(np.median(np.linalg.norm(fitted_attention, axis=1)))
    capped_diagnostic = project_ball(attention, diagnostic_radius)
    predictions["posthoc_training_median_cap"] = prior + capped_diagnostic @ basis.T
    diagnostics = dict(radius=radius, training_median_shift_norm=typical_shift,
                       attention_norm=raw_norms, bounded_norm=norms,
                       capped_pairs_by_fraction={str(f): int(np.sum(raw_norms > f * typical_shift))
                                                 for f in (*CAP_SENSITIVITY, CAP_FRACTION)},
                       posthoc_training_median_radius=diagnostic_radius,
                       posthoc_capped_pairs=int(np.sum(raw_norms > diagnostic_radius)),
                       zero_radius_exact=True)
    return predictions, diagnostics


def evaluate(groups, cells):
    basis, scale, queries = fit_coordinates(groups, cells)
    lookup = {(g["line"], g["day"]): g for g in groups}
    rows, design, predictions_all = [], {}, {}
    for day, end in TRANSITIONS:
        key = f"{day}_{end}"
        sources = sorted((g for g in groups if g["day"] == day and
                          (g["line"], end) in lookup), key=lambda g: g["line"])
        roles = {}
        for role in ("train", "test"):
            pairs = [(g, lookup[g["line"], end]) for g in sources if g["split"] == role]
            assert all(t["split"] == role and s["unit"] == t["unit"] for s, t in pairs)
            source_features = [population_features(cells[s["population"]], basis, scale, queries)
                               for s, _ in pairs]
            roles[role] = pairs, tuple(np.stack(field) for field in zip(*source_features))
        train, features_train = roles["train"]
        test, features_test = roles["test"]
        units = np.array([s["unit"] for s, _ in test])
        train_units = sorted({s["unit"] for s, _ in train})
        assert len(train_units) == 1 and len(test) == 18 and len(set(units)) == 3
        assert not set(train_units).intersection(units)
        target_train = np.stack([cells[t["population"]].mean(0) for _, t in train])
        pred, diag = forecast(features_train, features_test, target_train, basis, units)
        # Reversing cell rows preserves all source features, including softmax pooling.
        reverse_error = 0.0
        for i, (s, _) in enumerate(test):
            rev = population_features(cells[s["population"]][::-1], basis, scale, queries)
            for k, feature in enumerate(rev):
                reverse_error = max(reverse_error, float(np.abs(feature - features_test[k][i]).max()))
        if reverse_error > 1e-10:
            raise ValueError("Source cell ordering altered an attention feature")
        target_test = np.stack([cells[t["population"]].mean(0) for _, t in test])
        for arm, estimate in pred.items():
            predictions_all[key, arm] = estimate
            losses = np.square(estimate - target_test).mean(1)
            correction = np.linalg.norm(estimate - pred["frozen_linear"], axis=1)
            for i, (s, t) in enumerate(test):
                rows.append(dict(task=key, line=s["line"], unit=s["unit"], arm=arm,
                                 source_population=s["population"], target_population=t["population"],
                                 source_cells=s["cells"], mse=losses[i], rmse=np.sqrt(losses[i]),
                                 departure_from_frozen_rms=correction[i] / np.sqrt(estimate.shape[1])))
        design[key] = dict(train_pairs=len(train), test_pairs=len(test), train_units=train_units,
                           radius=diag["radius"], training_median_shift_norm=diag["training_median_shift_norm"],
                           unbounded_attention_mean_norm=float(diag["attention_norm"].mean()),
                           bounded_attention_mean_norm=float(diag["bounded_norm"].mean()),
                           capped_pairs_by_fraction=diag["capped_pairs_by_fraction"], zero_radius_exact=diag["zero_radius_exact"],
                           posthoc_training_median_radius=diag["posthoc_training_median_radius"],
                           posthoc_capped_pairs=diag["posthoc_capped_pairs"],
                           source_order_max_abs=reverse_error)
    return rows, design, predictions_all


def main(archive, out):
    if out.exists():
        raise FileExistsError(out)
    groups, cells = load_frozen_archive(archive)
    rows, design, predictions = evaluate(groups, cells)
    # Days 2 and 3 are only endpoints in these three held-out queries.
    altered = [np.zeros_like(block) if g["split"] == "test" and g["day"] in (2, 3) else block
               for g, block in zip(groups, cells)]
    _, _, replay = evaluate(groups, altered)
    for key, value in predictions.items():
        np.testing.assert_array_equal(value, replay[key])
    summary = {}
    for task in design:
        part = [row for row in rows if row["task"] == task]
        summary[task] = {}
        for arm in sorted({row["arm"] for row in part}):
            selected = [row for row in part if row["arm"] == arm]
            units = {unit: float(np.mean([r["rmse"] for r in selected if r["unit"] == unit]))
                     for unit in sorted({r["unit"] for r in selected})}
            summary[task][arm] = dict(rmse=float(np.mean(list(units.values()))), units=units)
    primary = summary["1_3"]
    rivals = ("frozen_linear", "full_linear", "unbounded_attention", "joint_free", "bounded_covariance")
    candidate = primary["bounded_attention"]
    comparisons = {}
    for rival in rivals:
        reference = primary[rival]
        comparisons[rival] = dict(relative_reduction=1 - candidate["rmse"] / reference["rmse"],
                                  component_wins=sum(candidate["units"][u] < reference["units"][u]
                                                     for u in reference["units"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        staged = Path(temporary) / "scores"
        staged.mkdir()
        scores = staged / "unit_scores.csv"
        with scores.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        receipt = dict(primary_task="1_3", pca_width=WIDTH, query_count=QUERY_COUNT, query_seed=QUERY_SEED,
                       ridge_alpha=ALPHA, cap_fraction=CAP_FRACTION, cap_sensitivity=CAP_SENSITIVITY,
                       practical_gain=PRACTICAL_GAIN, comparisons=comparisons, wins_practical_comparison=all(
                           v["relative_reduction"] >= PRACTICAL_GAIN and v["component_wins"] >= 2
                           for v in comparisons.values()), design=design, summary=summary,
                       score_rows=len(rows), endpoint_mutation_predictions_exact=True, numpy=np.__version__,
                       hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (archive, archive.with_suffix(".json"), LOADER, Path(__file__), scores)})
        (staged / "result.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.rename(out)
    print(json.dumps({arm: entry["rmse"] for arm, entry in primary.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.archive, args.out)
