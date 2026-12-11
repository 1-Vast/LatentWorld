"""Rescore archived D2 predictions against the original Cuomo panel with NumPy."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PANEL = HERE.parents[1] / "2026-12-01-predictive-state" / "panel.npz"
ARMS = ("unpaired", "anchor25", "paired")
SEEDS = (7, 17, 29)


def average_distance(x, y):
    return np.linalg.norm(x[:, :, None, :] - y[:, None, :, :], axis=-1).mean(axis=(1, 2))


def scores(pred, target_mean, target_sd, target_cells, units):
    predicted_mean = pred.mean(axis=1)
    predicted_sd = pred.std(axis=1, ddof=0)
    energy = (2 * average_distance(pred, target_cells) - average_distance(pred, pred)
              - average_distance(target_cells, target_cells)) / np.sqrt(pred.shape[-1])
    return {unit: {"rmse": float(np.mean((predicted_mean[units == unit] - target_mean[units == unit])**2)**0.5),
                   "std_rmse": float(np.mean((predicted_sd[units == unit] - target_sd[units == unit])**2)**0.5),
                   "energy": float(energy[units == unit].mean())}
            for unit in np.unique(units)}


def run():
    with np.load(PANEL, allow_pickle=False) as data:
        train, test = [np.flatnonzero(data["labels"] == fold) for fold in ("train", "test")]
        assert (len(train), len(test)) == (59, 18)
        units = data["unit"][test]
        d0 = data["draws"][:, 0].astype(float).mean(axis=1)
        d2 = data["means"][:, 2]
        sd = data["stds"][test, 2]
        cells = data["draws"][test, 2].astype(float)
    mx, my = d0[train].mean(0), d2[train].mean(0)
    centered = d0[train] - mx
    weight = np.linalg.solve(centered.T @ centered + np.eye(d0.shape[-1]), centered.T @ (d2[train] - my))
    baseline_means = {"persistence": d0[test], "stage_mean": np.broadcast_to(my, d2[test].shape),
                      "paired_direct_ridge": (d0[test] - mx) @ weight + my}
    baselines = {name: {unit: float(np.mean((pred[units == unit] - d2[test][units == unit])**2)**0.5)
                        for unit in np.unique(units)} for name, pred in baseline_means.items()}
    digest = hashlib.sha256(PANEL.read_bytes()).hexdigest()
    maxima = {"rmse": 0.0, "std_rmse": 0.0, "energy": 0.0, "baseline_rmse": 0.0}
    per_seed = {}
    expected_anchors = np.sort(np.random.default_rng(832).permutation(len(train))[:15])
    for seed in SEEDS:
        log = json.loads((HERE / f"fit-{seed}.json").read_text(encoding="utf8"))
        assert (log["seed"], log["updates"], log["panel_sha256"], log["test_input"]) == (seed, 100, digest, "D0")
        assert log["target_permutation_invariant"] and len({a["initial_state_sha256"] for a in log["arms"].values()}) == 1
        expected = ([], train[expected_anchors].tolist(), train.tolist())
        assert tuple(log["arms"][a]["open_anchor_panel_rows"] for a in ARMS) == expected
        with np.load(HERE / f"predictions-{seed}.npz", allow_pickle=False) as saved:
            assert np.array_equal(saved["test_panel_rows"], test)
            per_seed[seed] = {}
            for arm in ARMS:
                p = saved[arm].astype(float)
                assert p.shape == (18, 16, 16) and np.isfinite(p).all()
                actual = scores(p, d2[test], sd, cells, units)
                per_seed[seed][arm] = actual
                for unit, metrics in actual.items():
                    for name, value in metrics.items():
                        maxima[name] = max(maxima[name], abs(value - log["arms"][arm]["units"][unit][name]))
                for name in ("rmse", "std_rmse", "energy"):
                    macro = np.mean([v[name] for v in actual.values()])
                    maxima[name] = max(maxima[name], abs(macro - log["arms"][arm]["macro"][name]))
        for name, grouped in baselines.items():
            for unit, value in grouped.items():
                maxima["baseline_rmse"] = max(maxima["baseline_rmse"], abs(value - log["baselines_by_unit"][name][unit]))
    assert max(maxima.values()) < 1e-6, maxima
    by_unit = {arm: {unit: {metric: float(np.mean([per_seed[s][arm][unit][metric] for s in SEEDS]))
                           for metric in ("rmse", "std_rmse", "energy")} for unit in np.unique(units)} for arm in ARMS}
    macro = {arm: {metric: float(np.mean([values[metric] for values in grouped.values()]))
                   for metric in ("rmse", "std_rmse", "energy")} for arm, grouped in by_unit.items()}
    receipt = dict(panel_sha256=digest, n_train=len(train), test_units=dict(zip(*np.unique(units, return_counts=True))),
                   maxima_against_server=maxima, baselines_by_unit=baselines, per_seed=per_seed, by_unit=by_unit, macro=macro)
    receipt["test_units"] = {unit: int(n) for unit, n in receipt["test_units"].items()}
    (HERE / "verification.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({"macro": macro, "baselines": baselines, "max_discrepancy": maxima}, indent=2))


if __name__ == "__main__":
    run()
