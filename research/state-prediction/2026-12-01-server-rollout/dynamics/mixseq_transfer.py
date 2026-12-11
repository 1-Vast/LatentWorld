"""Compare frozen developmental state slopes with target-only and zero slopes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


RIDGE = 1.
SCALE_FLOOR = .05
ARMS = ("jerber_frozen", "target_only", "zero_slope")


def scale(values):
    return values.std(0).clip(min=SCALE_FLOOR)


def ridge(x, y):
    gram = x.T @ x / len(x)
    return np.linalg.solve(gram + RIDGE * np.eye(x.shape[1]), x.T @ y / len(x))


def source_slope(history):
    incoming = history[:, :-1]
    spread = scale(incoming.reshape(-1, history.shape[-1]))
    change = np.diff(history, axis=1)
    state = (incoming - incoming.mean(0)) / spread
    response = (change - change.mean(0)) / spread
    return ridge(state.reshape(-1, history.shape[-1]), response.reshape(-1, history.shape[-1]))


def predict(source_train, final_train, condition_train, source_test, condition_test, frozen):
    center, spread = source_train.mean(0), scale(source_train)
    state_train = (source_train - center) / spread
    state_test = (source_test - center) / spread
    delta_train = (final_train - source_train) / spread
    chemical_center, chemical_scale = condition_train.mean(0), scale(condition_train)
    c_train = (condition_train - chemical_center) / chemical_scale
    c_test = (condition_test - chemical_center) / chemical_scale
    state_coef = ridge(c_train, state_train)
    mean_delta = delta_train.mean(0)
    delta_coef = ridge(c_train, delta_train - mean_delta)
    train_state_residual = state_train - c_train @ state_coef
    test_state_residual = state_test - c_test @ state_coef
    train_delta_residual = delta_train - (mean_delta + c_train @ delta_coef)
    common = mean_delta + c_test @ delta_coef
    coefficients = dict(jerber_frozen=frozen, target_only=ridge(train_state_residual, train_delta_residual),
                        zero_slope=np.zeros_like(frozen))
    estimates = {name: source_test + (common + test_state_residual @ slope) * spread
                 for name, slope in coefficients.items()}
    return estimates, coefficients


def predict_fold(source, rna, conditions, test, frozen):
    train = ~test
    return predict(source[train], rna[train], conditions[train], source[test], conditions[test], frozen)


def scores(drug, rna, predictions):
    return {str(name): {arm: float(np.sqrt(np.square(value[drug == name] - rna[drug == name]).mean(1)).mean())
                        for arm, value in predictions.items()} for name in np.unique(drug)}


def macro(per_drug):
    return {arm: float(np.mean([row[arm] for row in per_drug.values()])) for arm in ARMS}


def verify(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    archive = path.parent / result["prediction_file"]
    assert result["prediction_sha256"] == sha256(archive.read_bytes()).hexdigest()
    with np.load(archive, allow_pickle=False) as data:
        replay = scores(data["drug"], data["actual_rna"], {arm: data[arm] for arm in ARMS})
        for drug, row in replay.items():
            np.testing.assert_allclose([row[arm] for arm in ARMS],
                                       [result["by_drug"][drug][arm] for arm in ARMS], rtol=0, atol=1e-14)
        np.testing.assert_allclose(list(macro(replay).values()), list(result["macro_rmse"].values()),
                                   rtol=0, atol=1e-14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        print(f"Verified {args.verify}", flush=True)
        return
    if not args.panel or not args.out:
        parser.error("supply --panel and --out")
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.panel, allow_pickle=False) as data:
        source, rna, history, conditions = (np.asarray(data[key], dtype=float) for key in
                                            ("source", "rna", "jerber", "conditions"))
        drug, cell, row, genes, symbols = [data[key] for key in ("drug", "cell", "row", "gene", "symbol")]
    assert source.shape == rna.shape == (len(drug), len(genes))
    assert len(genes) >= 4 and history.shape[2] == len(genes)
    frozen = source_slope(history)
    predictions = {name: np.empty_like(rna) for name in ARMS}
    folds = {}
    for held in np.unique(drug):
        test = drug == held
        estimates, weights = predict_fold(source, rna, conditions, test, frozen)
        poison = rna.copy()
        poison[test] = 1e6
        control, _ = predict_fold(source, poison, conditions, test, frozen)
        null, _ = predict_fold(source, rna, conditions, test, np.zeros_like(frozen))
        np.testing.assert_array_equal(null["jerber_frozen"], estimates["zero_slope"])
        for name, estimate in estimates.items():
            np.testing.assert_array_equal(estimate, control[name])
            predictions[name][test] = estimate
        folds[str(held)] = {"training_rows": int((~test).sum()), "test_rows": int(test.sum()),
                            "target_only_slope": weights["target_only"].tolist(),
                            "test_rna_replacement_invariant": True, "zero_frozen_matches_zero_slope": True}
    assert all(np.isfinite(v).all() for v in predictions.values())
    archive = args.out / "mixseq_transfer_predictions.npz"
    np.savez_compressed(archive, drug=drug, cell=cell, row=row, gene=genes, symbol=symbols,
                        actual_rna=rna, input_control=source, **predictions)
    per_drug = scores(drug, rna, predictions)
    result = {
        "panel_sha256": sha256(args.panel.read_bytes()).hexdigest(),
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "prediction_file": archive.name,
        "prediction_sha256": sha256(archive.read_bytes()).hexdigest(),
        "ridge": RIDGE, "scale_floor": SCALE_FLOOR, "genes": dict(zip(symbols.tolist(), genes.tolist())),
        "frozen_jerber_slope": frozen.tolist(), "folds": folds, "by_drug": per_drug, "macro_rmse": macro(per_drug),
    }
    receipt = args.out / "mixseq_transfer_scores.json"
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    verify(receipt)
    print(json.dumps(result["macro_rmse"], indent=2), flush=True)


if __name__ == "__main__":
    main()
