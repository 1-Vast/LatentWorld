"""Replay each biological holdout using only the other complete factorial units."""
import argparse
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


# Canonical row order 00, 01, 10, 11. Columns are mean, history, suffix, interaction.
CONTRAST = np.array([[1, -1, -1, 1], [1, -1, 1, -1],
                     [1, 1, -1, -1], [1, 1, 1, 1]], dtype=float)


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-6, equal_nan=False)


def risk(truth, prediction):
    error = prediction - truth
    effects = CONTRAST.T @ error / 4
    endpoint = np.mean(error ** 2)
    parts = np.mean(effects ** 2, axis=1)
    same(parts.sum(), endpoint)
    branch = error[[1, 3]] - error[[0, 2]]
    double = np.mean((branch[1] - branch[0]) ** 2)
    same(double, 16 * parts[3])
    return dict(endpoint=float(endpoint), grand_mean=float(parts[0]),
                marginal_history=float(parts[1]), marginal_suffix=float(parts[2]),
                interaction=float(parts[3]), double_difference=float(double),
                suffix_after_vehicle=float(np.mean(branch[0] ** 2)),
                suffix_after_stim=float(np.mean(branch[1] ** 2)))


def replay(a, train_cells, truth):
    # train_cells[unit, arm, gene] is created without consulting any held outcome.
    g, history, suffix, joint = CONTRAST.T @ train_cells.mean(axis=0) / 4
    unit_effects = np.stack([CONTRAST.T @ values / 4 for values in train_cells])
    same(a["train_effects"], unit_effects)
    coef = np.stack((history, suffix, joint))
    power = np.sum(coef**2, axis=1)
    # Mean across distinct unit pairs is an independent form of the signal estimator.
    pair_energy = np.mean([np.sum(u[1:] * v[1:], axis=1)
                           for u, v in combinations(unit_effects, 2)], axis=0)
    lower = np.maximum(power, 1e-20)
    shrink = np.clip((pair_energy + lower - power) / lower, 0., 1.)
    same(a["shrink"], shrink)
    for key, value in zip(("g", "H", "A", "J"), (g, history, suffix, joint)):
        same(a[key], value)
    full = CONTRAST @ np.stack((g, history, suffix, joint))
    additive = full - CONTRAST[:, 3, None] * joint
    same(a["full"], full)
    same(a["add"], additive)
    predictions = {"full": full, "add": additive}
    shrunken = shrink[:, None] * coef
    shrunken_direct = g + CONTRAST[:, 1:] @ shrunken
    same(a["shrinkdirect"], shrunken_direct)
    predictions["shrinkdirect"] = shrunken_direct
    for weight in (1, 4):
        d = a[f"D{weight}"]
        same(d.T @ d, np.eye(2))
        target = np.stack((history, suffix, np.sqrt(weight) * joint))
        # This checks the global optimum even with ties at the rank-two cutoff.
        # For a strict spectral gap, also check predictions against our own basis.
        eigenvalues = np.linalg.eigvalsh(target @ target.T)
        resid = target - (target @ d) @ d.T
        energy = max(float(np.sum(target ** 2)), 1e-15)
        same(np.sum(resid ** 2) / energy, max(float(eigenvalues[0]), 0.) / energy)
        if eigenvalues[1] - eigenvalues[0] > 1e-7 * energy:
            own = np.linalg.svd(target, full_matrices=False)[2][:2].T
            same((target @ d) @ d.T, (target @ own) @ own.T)

        histories = np.array([-1., 1.])
        cut = np.column_stack((histories, histories[:, None] * (history @ d)))
        same(a[f"cut{weight}"], cut)
        forecasts, merged = [], []
        for m, z0, z1 in cut:
            initial = np.array([z0, z1])
            for action in (-1, 1):
                velocity = action * ((suffix + m * joint) @ d)
                midpoint = initial + .375 * velocity
                end = midpoint + .625 * velocity
                same(end, initial + velocity)
                forecasts.append(g + end @ d.T)
                merged.append(g + action * (suffix @ d) @ d.T)
        forecast = np.stack(forecasts)
        same(a[f"pred{weight}"], forecast)
        same(a[f"merge{weight}"], merged)
        same(forecast, g + ((full - g) @ d) @ d.T)
        same(forecast[3] - forecast[2] - forecast[1] + forecast[0],
             4 * (joint @ d) @ d.T)
        predictions[f"pred{weight}"] = forecast
        predictions[f"merge{weight}"] = np.stack(merged)
        sh_basis = a[f"Dshrunk{weight}"]
        same(sh_basis.T @ sh_basis, np.eye(2))
        sh_target = shrunken * np.array([1., 1., np.sqrt(weight)])[:, None]
        sh_energy = max(float(np.sum(sh_target**2)), 1e-15)
        sh_lost = sh_target - (sh_target @ sh_basis) @ sh_basis.T
        same(np.sum(sh_lost**2) / sh_energy,
             max(float(np.linalg.eigvalsh(sh_target @ sh_target.T)[0]), 0.) / sh_energy)
        same(a[f"cutshrunk{weight}"],
             np.column_stack((histories, histories[:, None] * (shrunken[0] @ sh_basis))))
        sh_pred = g + ((shrunken_direct - g) @ sh_basis) @ sh_basis.T
        same(a[f"shrunk{weight}"], sh_pred)
        predictions[f"shrunk{weight}"] = sh_pred
    return {method: risk(truth, pred) for method, pred in predictions.items()}


def audit(panel, run):
    from factorial_flow import fit_fold

    with np.load(panel, allow_pickle=False) as raw:
        y = raw["expression"]
        unit = raw["unit"].astype(str)
        h, s = raw["history"], raw["suffix"]
        gene = raw["gene"].astype(str)
    if (y.shape != (len(unit), len(gene)) or len(set(gene)) != len(gene)
            or not np.isin(h, [0, 1]).all() or not np.isin(s, [0, 1]).all()):
        raise ValueError("invalid panel dimensions, duplicated gene, or nonbinary action")
    arm = 2 * h.astype(int) + s.astype(int)
    order = {}
    for name in np.unique(unit):
        rows = np.flatnonzero(unit == name)
        rows = rows[np.argsort(arm[rows])]
        np.testing.assert_array_equal(arm[rows], np.arange(4))
        order[name] = rows
    results = {}
    genes_per_fold = {}
    poison_keys = []
    for path in sorted(run.glob("fold_*.npz")):
        with np.load(path, allow_pickle=False) as a:
            held = str(a["held"].item())
            if held in results:
                raise ValueError(f"repeated holdout {held}")
            names = sorted(set(order) - {held})
            np.testing.assert_array_equal(sorted(a["units"].astype(str)), names)
            tr = np.stack([order[name] for name in names])
            te = order[held]
            np.testing.assert_array_equal(a["train_rows"], tr)
            np.testing.assert_array_equal(a["test_rows"], te)
            # Float64 accumulation gives consistent training statistics for float32 inputs.
            train = np.asarray(y[tr], dtype=float)
            genes = np.flatnonzero(np.isfinite(train).all(axis=(0, 1))
                                   & (train[:, 0].mean(0) > np.log(2.)))
            np.testing.assert_array_equal(a["score"], genes)
            truth = np.asarray(y[te][:, genes], dtype=float)
            if not np.isfinite(truth).all():
                raise ValueError("held RNA missing on training-defined scoring support")
            same(a["truth"], truth)
            results[held] = replay(a, train[:, :, genes], truth)
            genes_per_fold[held] = len(genes)
            # Invoke the actual producer, not our own implementation. Replace every
            # held gene in every arm; preserve plans, biological IDs and all train rows.
            poisoned = y.copy()
            poisoned[te] = (np.array([17., -3., 29., -13.])[:, None]
                            + (np.arange(len(gene)) % 11)[None, :])
            blind = fit_fold(poisoned, unit, h, s, held)
            poison_keys = sorted(blind)
            for key in poison_keys:
                actual = np.asarray(blind[key])
                if actual.dtype.kind in "biufc":
                    same(actual, a[key])
                else:
                    np.testing.assert_array_equal(actual, a[key])
    if set(results) != set(order):
        raise ValueError("incomplete biological holdouts")
    return results, genes_per_fold, poison_keys


def check_csv(path, results):
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            held, method, metric = row["held"], row["method"], row["metric"]
            models = results[held]
            if method not in models or metric not in models[method]:
                continue
            key = (held, method, metric)
            if key in seen:
                raise ValueError(f"repeated score {key}")
            seen.add(key)
            same(float(row["mse"]), models[method][metric])
    expected = {(h, m, t) for h, by_model in results.items()
                for m, values in by_model.items() for t in values}
    if seen != expected:
        raise ValueError(f"missing score rows: {expected - seen}")
    return len(seen)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    results, sizes, keys = audit(args.panel, args.run)
    checked = check_csv(args.run / "scores.csv", results)
    first = next(iter(results.values()))
    macro = {m: {k: float(np.sqrt(np.mean([fold[m][k] for fold in results.values()])))
                 for k in first[m]} for m in first}
    main_report = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(args.panel.read_bytes()).hexdigest()
    if main_report["panel_sha256"] != digest or set(main_report["units"]) != set(results):
        raise ValueError("source or biological units differ from production summary")
    for method, risks in macro.items():
        for metric, value in risks.items():
            same(main_report["macro_rmse"][method][metric], value)
    report = dict(verified=True, heldout_units=len(results), genes_per_fold=sizes,
                  matched_csv_values=checked, producer_test_poison_keys=keys,
                  unit_macro_rmse=macro, heldout_mse=results,
                  scope="Train-only replay plus actual fold fit with all held expression replaced; "
                        "input normalization preceding this panel is outside this audit. An endpoint factorial alone "
                        "cannot validate an unmeasured midpoint or within-unit cell trajectories.")
    target = args.out or args.run / "verification.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
