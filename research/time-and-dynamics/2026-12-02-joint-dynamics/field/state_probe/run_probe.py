"""Analyze equal-rank source RNA projections with one fixed direct ridge readout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from field import measures, split_panel


RANKS = (4, 8, 16, 32)
RIDGE = 1.


def ridge(source, target):
    gram = source @ source.T
    return source.T @ np.linalg.solve(gram + RIDGE*np.eye(len(source)), target)


def evaluate(path, name):
    histories, unit, genes, experiment, fit, development, _ = split_panel(path, name)
    training, held = histories[fit], histories[development]
    center = training[:, 0].mean(0)
    source, query = training[:, 0] - center, held[:, 0] - center
    future = training[:, 1:].reshape(len(training), -1)
    offset = future.mean(0)
    coefficients = ridge(source, future - offset)
    orthogonal = {
        "pca": np.linalg.svd(source, full_matrices=False)[2].T,
        "future_supervised": np.linalg.svd(coefficients, full_matrices=False)[0],
    }
    pca_rank = np.linalg.matrix_rank(source)
    future_rank = np.linalg.matrix_rank(coefficients)
    assert min(pca_rank, future_rank) >= max(RANKS)
    target = held[:, 1:]
    group = (experiment if name == "Cuomo" else unit)[development]
    predictions = {"full_rna": (offset + query @ coefficients).reshape(target.shape)}
    for label, basis in orthogonal.items():
        for rank in RANKS:
            selected = basis[:, :rank]
            projected = source @ selected
            weights = ridge(projected, future - offset)
            predictions[f"{label}_{rank}"] = (offset + query @ selected @ weights).reshape(target.shape)
    result = {"input_sha256": sha256(path.read_bytes()).hexdigest(), "fit_rows": np.flatnonzero(fit).tolist(),
              "development_rows": np.flatnonzero(development).tolist(),
              "scores": {arm: measures(prediction, target, group) for arm, prediction in predictions.items()}}
    arrays = {**predictions, "target": target, "group": group, "genes": genes,
              "initial": held[:, 0], "pca_basis": orthogonal["pca"][:, :max(RANKS)],
              "future_supervised_basis": orthogonal["future_supervised"][:, :max(RANKS)]}
    return result, arrays


def verify(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    archive = path.parent / "predictions.npz"
    assert result["prediction_sha256"] == sha256(archive.read_bytes()).hexdigest()
    with np.load(archive, allow_pickle=False) as stored:
        for dataset, record in result["datasets"].items():
            target, group = stored[f"{dataset}_target"], stored[f"{dataset}_group"]
            for model, metrics in record["scores"].items():
                replay = measures(stored[f"{dataset}_{model}"], target, group)
                np.testing.assert_allclose(replay["by_step"], metrics["by_step"], atol=1e-12, rtol=0)
                assert replay["by_group"].keys() == metrics["by_group"].keys()
                for group_id in replay["by_group"]:
                    np.testing.assert_allclose(replay["by_group"][group_id], metrics["by_group"][group_id],
                                               atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuomo", type=Path)
    parser.add_argument("--jerber", type=Path)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        print(f"Verified {args.verify}", flush=True)
        return
    if not args.cuomo or not args.jerber:
        parser.error("supply --cuomo and --jerber")
    args.out.mkdir(exist_ok=True, parents=True)
    datasets, arrays = {}, {}
    for dataset, path in (("Cuomo", args.cuomo), ("Jerber", args.jerber)):
        datasets[dataset], vectors = evaluate(path, dataset)
        arrays.update({f"{dataset}_{name}": value for name, value in vectors.items()})
    archive, receipt = (args.out / name for name in ("predictions.npz", "scores.json"))
    np.savez_compressed(archive, **arrays)
    result = {"mode": "direct_multihorizon", "ranks": RANKS, "ridge": RIDGE, "datasets": datasets,
              "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "prediction_sha256": sha256(archive.read_bytes()).hexdigest()}
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    verify(receipt)
    print(json.dumps({k: {m: item["by_step"] for m, item in entry["scores"].items()}
                      for k, entry in datasets.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
