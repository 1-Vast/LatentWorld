"""Cross-fit an open-loop RNA rollout on the two public GSE306207 sample numbers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from successor import PCASuccessor, condition_design


PATHS = ("first_72h", "withdrawal_144h", "sequence_144h")
ARMS = ("pca_successor", "same_path_training_endpoint", "training_delta", "persistence",
        "measured_restart")
CONDITIONS = np.eye(3)


def predict(train, initial):
    source, target = train[[0, 1, 1]], train[1:]
    model = PCASuccessor.fit(source, target, CONDITIONS, rank=1, ridge=1., shrink=.5)
    first = model.step(initial[None, :], CONDITIONS[:1])
    last = model.step(np.repeat(first, 2, axis=0), CONDITIONS[1:])
    predictions = {
        "pca_successor": np.vstack((first, last)),
        "same_path_training_endpoint": target.copy(),
        "training_delta": initial + target - train[0],
        "persistence": np.broadcast_to(initial, target.shape),
    }
    return model, predictions


def rms(error):
    return float(np.sqrt(np.square(error).mean()))


def score(truth, predictions):
    actual_delta = truth[2] - truth[1]
    result = {}
    for name, estimate in predictions.items():
        measures = {path: rms(error) for path, error in zip(PATHS, estimate - truth, strict=True)}
        measures["branch_delta"] = rms((estimate[2] - estimate[1]) - actual_delta)
        result[name] = measures
    return result


def evaluate(training, held, genes):
    keep = training.max(0) >= 1.
    train, test = np.log1p(training[:, keep]), np.log1p(held[:, keep])
    model, predictions = predict(train, test[0])
    restarted = model.step(np.repeat(test[1:2], 2, axis=0), CONDITIONS[1:])
    predictions["measured_restart"] = np.vstack((predictions["pca_successor"][0], restarted))
    assert np.allclose(model.slope, 0., atol=1e-12)
    projected = (train[3] - train[2]) @ model.basis
    observed = train[3] - train[2]
    fraction = float(np.sum(projected**2) / np.sum(observed**2))
    shifted = held.copy()
    shifted[1:] = 1e8
    _, replay = predict(train, np.log1p(shifted[0, keep]))
    for arm in replay:
        np.testing.assert_array_equal(predictions[arm], replay[arm])
    encoded = model.encode(train[[0, 1, 1]])
    design = condition_design(len(encoded), CONDITIONS)
    record = {
        "genes": int(keep.sum()),
        "training_centered_source_rank": int(np.linalg.matrix_rank(train[[0, 1, 1]] - model.center)),
        "condition_design_rank": int(np.linalg.matrix_rank(design)),
        "conditioned_state_residual_rank": int(np.linalg.matrix_rank(
            encoded - design @ model.mean_source, tol=1e-10)),
        "train_branch_contrast_energy_retained": fraction,
        "test_branch_contrast_rms": rms(test[3] - test[2]),
        "held_targets_replacement_invariant": True,
        "scores": score(test[1:], predictions),
    }
    return record, {"gene": genes[keep], "train": train, "initial": test[0],
                    "measured": test[1:], **predictions}


def verify(receipt):
    result = json.loads(receipt.read_text(encoding="utf-8"))
    archive = receipt.parent / result["prediction_file"]
    assert result["prediction_sha256"] == sha256(archive.read_bytes()).hexdigest()
    with np.load(archive, allow_pickle=False) as stored:
        for direction, detail in result["folds"].items():
            arms = {arm: stored[f"{direction}_{arm}"] for arm in ARMS}
            recalculated = score(stored[f"{direction}_measured"], arms)
            for arm in ARMS:
                np.testing.assert_allclose(list(recalculated[arm].values()), list(detail["scores"][arm].values()),
                                           rtol=0, atol=1e-14)
    recalculated_macro = macro(result["folds"])
    for arm in ARMS:
        np.testing.assert_allclose(list(recalculated_macro[arm].values()), list(result["macro_rmse"][arm].values()),
                                   rtol=0, atol=1e-14)


def macro(folds):
    return {arm: {path: float(np.mean([value["scores"][arm][path] for value in folds.values()]))
                  for path in (*PATHS, "branch_delta")} for arm in ARMS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        print(f"Verified {args.verify}")
        return
    if not args.panel or not args.out:
        parser.error("supply --panel and --out for fitting")
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.panel, allow_pickle=False) as archive:
        tpm, genes = archive["tpm"], archive["gene"]
        origin = {key: archive[key].tolist() for key in (
            "workbook_name", "workbook_sha256", "sample_soft_sha256", "column", "title", "gsm")}
    assert tpm.shape == (2, 4, len(genes)) and np.isfinite(tpm).all() and (tpm >= 0).all()
    folds, arrays = {}, {}
    for first, second in ((0, 1), (1, 0)):
        key = f"{first+1}_to_{second+1}"
        folds[key], vectors = evaluate(tpm[first], tpm[second], genes)
        arrays.update({f"{key}_{name}": value for name, value in vectors.items()})
    archive = args.out / "gse306207_predictions.npz"
    np.savez_compressed(archive, **arrays)
    result = {
        "source": origin, "panel_sha256": sha256(args.panel.read_bytes()).hexdigest(),
        "code_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ("gse306207.py", "successor.py")},
        "prediction_file": archive.name, "prediction_sha256": sha256(archive.read_bytes()).hexdigest(),
        "folds": folds, "macro_rmse": macro(folds),
    }
    receipt = args.out / "gse306207_scores.json"
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    verify(receipt)
    print(json.dumps(result["macro_rmse"], indent=2))


if __name__ == "__main__":
    main()
