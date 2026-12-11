"""Recompute field scores from persisted predictions and check the saved state."""
import json
from pathlib import Path

import numpy as np

from natural_kernel import balance


def main():
    root = Path("runs")
    result = {}
    for subset in ("primary", "cardiac"):
        folder = root / subset
        scores = json.loads((folder/"scores.json").read_text())
        if subset == "primary":
            scores = scores["scores"]
        errors = []
        n_states = 0
        for k, info in scores.items():
            with np.load(folder/(k+".npz")) as a:
                actual = a["actual"]
                preds = {x[5:]:a[x] for x in a.files if x.startswith("pred_")}
                if subset == "primary":
                    for h, scores_h in info["horizons"].items():
                        rows = a["test"] & (a["hour"] == float(h))
                        w = balance(a["pool"][rows], a["donor"][rows])
                        for n, v in preds.items():
                            err = v[rows] - actual[rows]
                            errors.append(abs(np.sqrt(w @ (err**2).mean(1)) - scores_h["endpoint"][n]))
                            cut = a["actual_cut"][rows].astype(np.float64)
                            forecast, truth = v[rows].astype(np.float64), actual[rows].astype(np.float64)
                            np.testing.assert_allclose(forecast-truth, (forecast-cut) - (truth-cut), atol=1e-13)
                    corrected = a["cut_prior"] + a["cut_innovation"] @ a["gain"]
                    np.testing.assert_allclose(corrected, a["saved_corrected_state"][a["cut_index"]], atol=1e-12)
                    np.testing.assert_allclose((corrected*a["decay"]) @ a["reader"], preds["future_update"], atol=1e-12)
                    np.testing.assert_allclose(corrected @ a["reader"], a["cut_future_update"], atol=1e-12)
                    for row in np.flatnonzero(a["j"] != a["k"]):
                        paired = np.flatnonzero((a["i"] == a["i"][row]) & (a["j"] == a["j"][row]) & (a["k"] == a["j"][row]))
                        assert len(paired) == 1
                        np.testing.assert_array_equal(corrected[row], corrected[paired[0]])
                        np.testing.assert_allclose(a["decay"][row], a["decay"][paired[0]]**2, atol=1e-12)
                        n_states += 1
                else:
                    matched = {}
                    for n, v in preds.items():
                        errors.append(abs(((v-actual)**2).mean() - info["endpoint_mse"][n]))
                    n = len(actual)
                    keep = ~np.eye(n,dtype=bool)
                    ids = np.arange(n)
                    for name in ("own", "alternate"):
                        matrix = a["wrong_"+name]
                        np.testing.assert_allclose(matrix[ids,ids], preds[name], atol=1e-13)
                        error = ((matrix-actual[:,None])**2).mean(axis=2)
                        matched[name] = error[keep].mean()-error[ids,ids].mean()
                    difference = matched["own"] - matched["alternate"]
                    errors.append(abs(difference-info["culture_specific_gain_mse"]))
        max_error = max(errors)
        assert max_error < 1e-12, max_error
        result[subset] = {"refit_independent": False, "scores_recomputed": len(errors),
                          "same_saved_state_short_and_long": n_states, "largest_error": max_error}
    (root / "verification.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
