"""Replay the FISH contrasts from saved per-fold arrays, using Gram-matrix ridge."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


def independently_fit(designs, outputs, held):
    grams = [x.T @ x for x in designs]
    spectra = [np.linalg.eigvalsh(g) for g in grams]
    largest = max(s[-1] for s in spectra)
    eig = np.concatenate([s[s > largest * 1e-12] for s in spectra])
    if len(eig) <= 2:
        fitted = [np.linalg.lstsq(x, y, rcond=1e-12)[0] for x, y in zip(designs, outputs)]
    else:
        def trace_residual(lam):
            return (eig / (eig + lam)).sum() - 2
        penalty = brentq(trace_residual, 0., 2 * eig.sum(), xtol=1e-14)
        fitted = [np.linalg.solve(g + penalty * np.eye(len(g)), x.T @ y)
                  for x, y, g in zip(designs, outputs, grams)]
    return [v @ w for v, w in zip(held, fitted)]


def replay(early, late, train, held, name, swapped=False):
    centered = early - early[train].mean(0)
    if swapped:
        centered[held, :, 4] = centered[held[::-1], :, 4]
    if name.endswith("_marginal"):
        centered = centered[..., :4]
    rms = np.sqrt(np.mean(centered[train]**2, axis=(0, 1)))
    centered /= np.where(rms > 1e-12, rms, 1)
    mean = late[train].mean(0)
    resid = late[train] - mean
    if name.startswith("contrast_direct"):
        training, testing = centered[train], centered[held]
        dx = [training[:, 1], training.reshape(len(train), -1)]
        xt = [testing[:, 1], testing.reshape(len(held), -1)]
        y = [resid[:, 2] - resid[:, 0], resid[:, 2] - resid[:, 1]]
        offset = np.column_stack(independently_fit(dx, y, xt))
        return offset + mean[2] - mean[[0, 1]]
    h = [1, 0, 1]
    dx = [centered[train, i] for i in h]
    xt = [centered[held, i] for i in h]
    Y = list(resid.T)
    if name.startswith("shared"):
        training = [dx[0], np.vstack(dx[1:])]
        testing = [xt[0], np.vstack(xt[1:])]
        off, tram = independently_fit(training, [Y[0], np.r_[Y[1], Y[2]]], testing)
        adjust = [off, *np.split(tram, 2)]
    elif name.startswith("route_direct"):
        adjust = independently_fit(dx, Y, xt)
    else:
        adjust = [np.zeros(len(held))] * 3
    endpoints = np.column_stack(adjust) + mean
    return endpoints[:, [2]] - endpoints[:, :2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with gzip.open(args.directory / "fish_joint_forecasts_weights.json.gz", "rt", encoding="utf-8") as f:
        archive = json.load(f)
    scored = json.loads((args.directory / "fish_joint_scores.json").read_text(encoding="utf-8"))
    ids = archive["culture_order"]
    largest = 0.
    all_errors = {}
    comparisons = 0
    for item in [*archive["full_and_halves"], *archive["paired"]]:
        single = "held" in item
        held = np.array([ids.index(u) for u in ([item["held"]] if single else item["units"])])
        train = np.setdiff1d(np.arange(len(ids)), held)
        cut, future = np.asarray(item["early"]), np.asarray(item["late"])
        jobs = ([(item["budget"], cut, False, item["forecasts"])] if single else
                [("own", cut, False, item["own"]), ("exchange", cut, True, item["exchanged"])])
        for draw in item.get("channel_shuffle", []):
            altered = cut.copy()
            altered[..., 4] = draw["early_J"]
            jobs.append(("shuffle", altered, False, draw["forecasts"]))
        for tag, features, swap, forecasts in jobs:
            for name, saved in forecasts.items():
                predicted = replay(features, future, train, held, name, swap)
                err = np.max(abs(predicted - np.asarray(saved["branch_BH"])))
                largest = max(largest, float(err))
                comparisons += predicted.size
                if tag == "all":
                    actual = future[held, 2, None] - future[held, :2]
                    all_errors.setdefault(name, []).append((predicted - actual)**2)
    score_error = 0.
    for name, rows in all_errors.items():
        rmse = np.sqrt(np.mean(np.vstack(rows), axis=0))
        target = [scored["original"][name][k]["rmse"] for k in ["B", "H"]]
        score_error = max(score_error, float(np.max(abs(rmse - target))))
    if max(largest, score_error) > 1e-8:
        raise AssertionError(f"Replay discrepancy: forecasts {largest:g}, scores {score_error:g}")
    result = {"checked_branch_forecasts": comparisons, "max_forecast_abs": largest,
              "max_full_budget_rmse_abs": score_error}
    (args.directory / "fish_joint_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
