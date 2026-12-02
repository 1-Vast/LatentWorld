"""Re-aggregate held-out same-cell readout and drug screening using NumPy."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def state_check():
    state = HERE / "state"
    record = json.loads((state / "results.json").read_text())
    assert record["panel_sha256"] == json.loads((state / "source.json").read_text())["panel_sha256"]
    seen = []
    with np.load(state / "cell_errors.npz") as data:
        for arm, reported in record["macro_rmse"].items():
            sites = []
            for site, metadata in record["folds"].items():
                assert not set(metadata["train_donors"]) & set(metadata["test_donors"])
                donor, mse = data[f"{site}_donor"], data[f"{site}_{arm}"]
                assert len(donor) == len(mse) == metadata["n_test"]
                scores = []
                for d in np.unique(donor):
                    rmse = float(np.sqrt(np.mean(mse[donor == d])))
                    np.testing.assert_allclose(rmse, record["by_site_donor"][site][arm][d], atol=1e-12, rtol=0)
                    scores.append(rmse)
                sites.append(np.mean(scores))
                if arm == "constant":
                    seen.extend(data[f"{site}_rows"])
            np.testing.assert_allclose(np.mean(sites), reported, atol=1e-12, rtol=0)
    assert len(set(seen)) == len(seen) == 4800
    return dict(arms=len(record["macro_rmse"]), test_cells=len(seen), folds=len(sites))


def decision_check():
    screen = HERE.parent / "2026-12-01-server-rollout/screen"
    out = HERE / "decision"
    record = json.loads((out / "results.json").read_text())
    with np.load(out / "predictions.npz") as predictions, np.load(screen / "functional.npz") as source, \
            np.load(screen / "server/functional-predictions.npz") as previous:
        assert set(predictions["fold"]) == set(range(20))
        error = 0.
        for row in record["rows"]:
            use = predictions["fold"] == row["fold"]
            arm = row["arm"]
            indices = predictions["rows"][use]
            drugs, cells = source["drug"][indices], source["cell"][indices]
            observed = source["log2fc"][indices]
            assert set(drugs) == set(row["held"])
            score = predictions[arm][use]
            if arm == "full":
                old = previous["fold"] == row["fold"]
                np.testing.assert_array_equal(previous["drug"][old], drugs)
                np.testing.assert_array_equal(previous["cell"][old], cells)
                error = max(error, float(np.max(np.abs(previous["rna_direct"][old] - score))))
            hits = []
            for cell in np.unique(cells):
                ids = np.flatnonzero(cells == cell)
                if len(ids) != 3:
                    continue
                activity = observed[ids] <= -1
                chosen = []
                for k in (1, 2):
                    cut = np.sort(score[ids])[-k]
                    high = score[ids] > cut + 1e-10
                    tied = np.abs(score[ids] - cut) <= 1e-10
                    chosen.append(activity[high].sum() + (k - high.sum()) * activity[tied].mean())
                hits.append(chosen)
            assert len(hits) == row["groups"]
            np.testing.assert_allclose(np.mean(hits, axis=0), [row["hit1"], row["hit2"]], atol=1e-10, rtol=0)
        assert error < 1e-5, error
    return dict(folds=20, arms=len(record["summary"]), baseline_max_difference=error)


if __name__ == "__main__":
    result = dict(state=state_check(), decision=decision_check())
    (HERE / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)
