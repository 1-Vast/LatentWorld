"""Re-test latent alignment with an outcome-blind, high-sensitivity anchor."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from alignment import (TIMES, direct_features, expand, fixed_alignment, log_units, raw_data, raw_units,
                       ridge, score)
from rectangles import PREFIXES


def evaluate(book, prior, out, scale):
    with np.load(prior / "predictions.npz") as data:
        target, wells = data["target"], data["well"]
        base_reference = data["same_suffix_reference"]
    reference, _, raw, vehicle = raw_data(book, scale)
    routes = np.array([(*p, a, b) for p in TIMES for a, b in product((0, 1), repeat=2)])
    vehicles = np.repeat(vehicle, 4)
    y = log_units(np.nanmean(raw, axis=2).ravel(), reference)
    features = direct_features(*routes.T)
    a, b = routes[:, 4], routes[:, 5]
    predictions = {}
    traces = {}
    for clock in PREFIXES:
        name = f"days{clock[0]}_gap{clock[1]}"
        with np.load(prior / f"{name}.npz") as frame:
            pars = frame["params"]
        valid = np.any(routes[:, :2] != clock, axis=1)
        repeats = valid & (a == b)
        neutral = expand(*routes.T, pars, 0.)
        sensitivity = expand(*routes.T, pars, 1.) - neutral
        menus = (valid & (a < b), valid & (a > b))
        chosen = [int(idx[np.argmax(abs(sensitivity[idx]))]) for idx in map(np.flatnonzero, menus)]
        traces[name] = {}
        for arm, anchor in (("AB", chosen[:1]), ("BA", chosen[1:]), ("both", chosen)):
            rho, unrestricted = fixed_alignment(y[anchor], neutral[anchor], sensitivity[anchor])
            forecast = neutral[~valid] + rho * sensitivity[~valid]
            train = repeats.copy()
            train[anchor] = True
            direct = ridge(features[train], y[train], features[~valid], .1)
            traces[name][arm] = {"anchor": routes[anchor].tolist(), "rho": rho, "unbounded": unrestricted,
                                 "sensitivity": sensitivity[anchor].tolist()}
            for key, f in ((f"aligned_{arm}", forecast), (f"direct_{arm}", direct)):
                predictions.setdefault(key, np.zeros(len(routes)))[~valid] = raw_units(f, reference) / vehicles[~valid]
    scores = {}
    _, old = score(target, wells, base_reference)
    lo, hi = np.nanmin(wells, axis=1), np.nanmax(wells, axis=1)
    for name, pred in predictions.items():
        values, weights = score(target, wells, pred)
        difference = (old - weights) / (len(old) / 2)
        values["technical_gain_vs_same_suffix"] = [
            float(np.sum(np.minimum(difference * lo, difference * hi))),
            float(np.sum(np.maximum(difference * lo, difference * hi)))]
        selected = a > b if name.endswith("_AB") else a < b if name.endswith("_BA") else a != b
        values["reciprocal_or_switch_rmse"] = float(np.sqrt(np.mean((target[selected] - pred[selected]) ** 2)))
        scores[name] = values
    np.savez_compressed(out / f"{scale}_predictions.npz", routes=routes, **predictions)
    return {"scores": scores, "anchors": traces}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("workbook", type=Path)
    p.add_argument("raw_dir", type=Path)
    p.add_argument("vehicle_dir", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    output = {key: evaluate(args.workbook, path, args.out, key)
              for key, path in (("raw", args.raw_dir), ("vehicle", args.vehicle_dir))}
    (args.out / "scores.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
