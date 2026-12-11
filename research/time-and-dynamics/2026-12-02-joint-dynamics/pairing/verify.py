"""Rescore archived predictions against the original held-out Cuomo groups."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PANEL = HERE.parents[1] / "2026-12-01-predictive-state"


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def check():
    panel = np.load(PANEL / "panel.npz")
    features = [s.split("_")[0] for s in json.loads((PANEL / "panel.json").read_text())["features"]]
    test = np.flatnonzero(panel["labels"] == "test")
    target = panel["means"][test, 2].astype(float)
    unit = panel["unit"][test]
    with np.load(HERE / "singlecell-inputs.npz") as source:
        common = [features.index(g) for g in source["genes"].tolist()]
        assert source["primary_liver"].shape == (832, 14)
    receipt = {}
    for name in ("", "singlecell-", "axis-control-", "lung-"):
        result = read(name + "results.json")
        scores = {}
        max_error = 0.
        with np.load(HERE / (name + "predictions.npz")) as predictions:
            np.testing.assert_array_equal(predictions["test_rows"], test)
            for row in result["rows"]:
                if name == "singlecell-":
                    arm = f"{row['source']}_{row['calibrated']}_{row['path']}"
                elif name in ("axis-control-", "lung-"):
                    arm = f"{row['source']}_{row['path']}"
                elif row["path"] == "direct":
                    arm = row["representation"]
                else:
                    arm = f"{row['representation']}_{row['fraction']}_{row['seed']}_{row['path']}"
                expected = target[:, common] if name in ("singlecell-", "axis-control-") else target
                group = unit == row["unit"]
                assert group.sum() == 6
                predicted = predictions[arm].astype(float)
                assert predicted.shape == expected.shape
                rmse = float(np.sqrt(np.mean((predicted[group] - expected[group]) ** 2)))
                max_error = max(max_error, abs(rmse - row["rmse"]))
                np.testing.assert_allclose(rmse, row["rmse"], atol=1e-6, rtol=0)
                scores.setdefault(arm, {})[row["unit"]] = rmse
            assert set(scores) == set(predictions.files) - {"test_rows"}
            assert all(len(groups) == 3 for groups in scores.values())
        if name in ("axis-control-", "lung-"):
            primary_source = "primary_lung" if name == "lung-" else "primary_liver"
            for path in ("open", "restart"):
                primary = np.mean(list(scores[f"{primary_source}_{path}"].values()))
                random = [np.mean(list(scores[f"random_{i}_{path}"].values())) for i in range(100)]
                assert int((np.array(random) <= primary).sum()) == result["summary"][path]["random_at_least_as_good"]
        receipt[name.rstrip("-") or "pairing"] = dict(arms=len(scores), units=3, max_error=max_error)
    return receipt


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
