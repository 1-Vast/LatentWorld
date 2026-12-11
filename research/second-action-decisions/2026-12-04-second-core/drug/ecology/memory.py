"""Test lagged exposure against the same finite-time response library read directly."""
import json
from pathlib import Path

import numpy as np

from composition import CALIBRATION, TIMES, Growth, coordinates, read, schedules, score


def predict(fixed, path, mode, observed):
    initial = fixed[0].mean(0)
    growth = np.log(fixed / fixed[0])
    h = growth - growth[:, :1]
    p0 = coordinates(initial)[:, 1]
    knots = coordinates(fixed[0])[:, :, 1]

    def lookup(k, drug, p):
        idx = np.argsort(knots[drug])
        return np.stack([np.interp(p, knots[drug, idx], h[k, drug, idx, s]) for s in (0, 1)], 1)

    events = []
    states = initial.copy()
    previous = 0
    for w, drug in enumerate(path):
        newfrac = coordinates(states)[:, 1]
        if mode == "observed" and w == 2:
            newfrac = coordinates(observed)[:, 1]
        if mode == "swapped" and w > 0:
            newfrac = np.roll(newfrac, 1)
        p = p0 if mode == "origin" or w == 0 else newfrac
        if drug != previous:
            events.append((w, drug, previous, p.copy()))
        # These observations are at 0, 7, 14, 21 and 28 actual days.
        k = 2 * (w + 1)
        total = growth[k, 0].copy()
        if mode == "reset":
            for begin in range(w + 1):
                a = path[begin]
                age = 1
                while age <= begin and path[begin - age] == a:
                    age += 1
                total += lookup(2 * age, a, p0) - lookup(2 * (age - 1), a, p0)
        else:
            for t, added, removed, event_p in events:
                age = 2 * (w + 1 - t)
                total += lookup(age, added, event_p) - lookup(age, removed, event_p)
        states = initial * np.exp(total)
        previous = drug
    return states


def menus(pred, truth):
    # All options in each group have identical treatment and dose before day 14.
    groups = [[8, 9, 10], [14, 17], [15, 18], [16, 19]]
    costs, hits = [], []
    for rows in groups:
        t, z = truth[rows], pred[rows]
        for col in range(3):
            if not np.isfinite(t[:, col] + z[:, col]).all():
                continue
            selected = np.isclose(z[:, col], np.min(z[:, col]), atol=1e-10, rtol=0)
            losses = t[:, col] - t[:, col].min()
            costs.append(float(losses[selected].mean()))
            hits.append(float(np.mean(losses[selected] < 1e-10)))
    return dict(regret=float(np.mean(costs)), hits=float(np.sum(hits)), n=len(hits))


def run():
    old = np.load("predictions.npz")
    arr, res = {}, {}
    for name in CALIBRATION:
        counts, area, _ = read(Path("authors/Validation/_Excel"), name)
        fixed = counts[:, :8]
        truth = np.log(counts[-1].sum(-1) / counts[0].sum(-1))
        area_truth = np.log(area[-1] / area[0])
        res[name] = {}
        for mode in ("origin", "state", "swapped", "observed", "reset", "constant", "total", "composition", "direct", "local", "skip", "swap", "restart"):
            if name + "." + mode in old:
                pred = old[name + "." + mode]
            else:
                pred = np.stack([predict(fixed, path, mode, counts[4, i]) for i, path in enumerate(schedules())])
            scores = score(pred, counts, area)
            scores["same_first_count"] = menus(np.log(pred.sum(-1)), truth)
            scores["same_first_area"] = menus(np.log(pred.sum(-1)), area_truth)
            arr[name + "." + mode], res[name][mode] = pred, scores
    np.savez_compressed("memory-predictions.npz", **arr)
    Path("memory-scores.json").write_text(json.dumps(res, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
