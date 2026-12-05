"""Follow up weak benchmarks with ridge sensitivity and globally unseen Day 3."""
import argparse
import json
from pathlib import Path

import numpy as np

import temporal as study


def ridge_sensitivity(groups, rna):
    records = {}
    for day in (1, 2, 3):
        source, target, _ = study.unpack(study.ordered_pairs(groups, 0, day, "train", complete=True))
        query, actual, units = study.unpack(study.ordered_pairs(groups, 0, day, "test", complete=True))
        axes = np.linalg.svd(rna[source] - rna[source].mean(0), full_matrices=False)[2]
        features = {name: study.standardized(x, source) for name, x in
                    (("full", rna), ("pca8", rna @ axes[:8].T), ("pca12", rna @ axes[:12].T),
                     ("pca24", rna @ axes[:24].T))}
        records[str(day)] = {
            str(alpha): {name: study.metric(study.ridge(x[source], rna[target], x[query], alpha),
                                            rna[actual], units) for name, x in features.items()}
            for alpha in (0.01, 0.1, 1, 10)}
    return records


def future_tail(groups, cells, rna):
    training = [row for row in groups if row["split"] == "train" and row["day"] <= 2]
    ids = [row["population"] for row in training]
    ref = np.stack([rna[[row["population"] for row in training if row["day"] == day]].mean(0)
                    for day in (0, 1, 2)])
    offsets = rna[ids] - ref[[row["day"] for row in training]]
    basis = np.linalg.svd(offsets, full_matrices=False)[2][:study.WIDTH].T
    sigma = np.stack([np.cov(cells[index] @ basis, rowvar=False) for index in ids]).mean(0)
    sigma = 0.9 * sigma + 0.1 * sigma.trace() / len(sigma) * np.eye(len(sigma))
    known = study.ordered_pairs(groups, 0, 1, "train") + study.ordered_pairs(groups, 1, 2, "train")
    source, target, _ = study.unpack(known)
    current_day = np.array([groups[k]["day"] for k in source])
    train_x = (rna[source] - ref[current_day]) @ basis
    train_y = (rna[target] - ref[current_day + 1]) @ basis
    query, truth, unit = study.unpack(study.ordered_pairs(groups, 2, 3, "test"))
    z = (rna[query] - ref[2]) @ basis
    linear_ref = 2 * ref[2] - ref[1]
    forecasts = {"raw_persistence": rna[query],
                 "linear_phase_only": np.broadcast_to(linear_ref, rna[truth].shape),
                 "linear_phase_with_raw_offset": rna[query] + ref[2] - ref[1],
                 "linear_phase_with_pca_offset": linear_ref + z @ basis.T,
                 "linear_phase_with_dynamic_ridge": linear_ref + study.ridge(train_x, train_y, z) @ basis.T}
    rates = {}
    for name, prior in (("full", sigma), ("isotropic", np.eye(len(sigma)) * sigma.trace() / len(sigma))):
        rate = study.fit_rate(prior, train_x, train_y, np.ones(len(train_x)))
        rates[name] = rate
        forecasts[f"linear_phase_with_ou_{name}"] = linear_ref + z @ study.contract(prior, rate, 1).T @ basis.T
    outputs = {name: study.metric(prediction, rna[truth], unit) for name, prediction in forecasts.items()}
    return dict(train_populations=len(ids), latest_training_day=2, test_populations=len(query), rates=rates, scores=outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups, cells = study.DATA.load_archive(args.archive)
    rna = np.stack([cloud.mean(0) for cloud in cells])
    result = dict(archive_sha256=study.DATA.digest(args.archive), script_sha256=study.DATA.digest(Path(__file__)),
                  temporal_sha256=study.DATA.digest(Path(study.__file__)),
                  sensitivity=ridge_sensitivity(groups, rna), untouched_training_phase=future_tail(groups, cells, rna))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["untouched_training_phase"]))


if __name__ == "__main__":
    main()
