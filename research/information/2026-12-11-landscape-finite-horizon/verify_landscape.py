"""Audit matrix transitions and real-route contrasts from saved state and labels."""

import json
from pathlib import Path
import sys

import numpy as np


def uniformize(Q, dt):
    """Independent positive-probability evaluation of the matrix exponential."""
    rate = float(np.max(-np.diag(Q)))
    if rate == 0:
        return np.eye(len(Q))
    P = np.eye(len(Q)) + Q / rate
    assert P.min() >= -1e-12
    weight = np.exp(-rate * dt)
    weighted = weight * np.eye(len(Q))
    step = weighted
    for i in range(1, 180):
        step = (step @ P) * (rate * dt / i)
        weighted += step
    return weighted


def advance(p, old, current, Q, tau, n=16):
    if tau == 0 or old == current:
        return p @ uniformize(Q[current], 1), float(current)
    for k in range(n):
        weight = current + (old - current) * np.exp(-(k + .5) / (n * tau))
        p = p @ uniformize(Q[0] + weight * (Q[1] - Q[0]), 1/n)
    return p, current + (old - current) * np.exp(-1/tau)


def common(x):
    y = x[..., :4].copy()
    if x.shape[-1] == 5:
        y[..., 0] += x[..., 4]
    return y


def main(folder):
    path = Path(folder)
    document = json.loads((path / "scores.json").read_text(encoding="utf-8"))
    worst = 0.
    checked = 0
    observed = {}

    def check(x, y):
        nonlocal worst, checked
        worst = max(worst, float(np.max(np.abs(x-y))))
        checked += 1
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)

    for day, modes in document["scores"].items():
        with np.load(path / (day + ".npz"), allow_pickle=False) as archive:
            observed[day] = {}
            for route in ("01", "10"):
                a, b = map(int, route)
                y = archive[f"whole_day_{route}_truth"].mean(0)
                pred_before = archive[f"whole_day_{a}{a}_truth"].mean(0)
                pred_after = archive[f"whole_day_{b}{b}_truth"].mean(0)
                observed[day][route] = dict(
                    switch_minus_previous=(y-pred_before).tolist(),
                    switch_minus_current=(y-pred_after).tolist(),
                    marker_occupancy_change=(y[1]-y[0]).tolist(),
                    distance_to_previous=np.linalg.norm(y-pred_before,axis=1).tolist(),
                    distance_to_current=np.linalg.norm(y-pred_after,axis=1).tolist())
            for mode, result in modes.items():
                for kind in ("coarse", "coarse_branch", "Pax6", "Sox2"):
                    Q = archive[f"{mode}_{kind}_q"]
                    for q in Q:
                        check(q.sum(1), 0)
                        np.testing.assert_allclose(uniformize(q, .5) @ uniformize(q, .5),
                                                   uniformize(q, 1.), atol=1e-12, rtol=0)
                    for route in ("00", "01", "10", "11"):
                        a, b = map(int, route)
                        two = np.stack([archive[f"{mode}_{kind}_{a}{rep}_cut"] for rep in "AB"])
                        first = two @ uniformize(Q[b], 1.)
                        second = first @ uniformize(Q[b], 1.)
                        check(common(np.stack((first, second), axis=1)), archive[f"{mode}_{route}_{kind}"])
                for route, methods in result["by_route"].items():
                    base = route[0] * 2
                    truth = archive[f"{mode}_{route}_truth"]
                    counterpart = archive[f"{mode}_{base}_truth"]
                    a, b = map(int, route)
                    p = np.stack([archive[f"{mode}_constant_cut_{a}{r}"] for r in "AB"])
                    tau = float(archive[f"{mode}_tau"])
                    Q = archive[f"{mode}_constant_q"]
                    first, m = advance(p, a, b, Q, tau)
                    second, _ = advance(first, m, b, Q, tau)
                    check(np.stack((first, second), axis=1), archive[f"{mode}_{route}_exposure_memory"])
                    for model, outcome in methods.items():
                        p = archive[f"{mode}_{route}_{model}"]
                        s = archive[f"{mode}_{base}_{model}"]
                        check(np.sqrt(((p-s-truth+counterpart)**2).mean((0,2))), outcome["branch"])
                        check(np.sqrt(((p-truth)**2).mean((0,2))), outcome["fact"])
                        check(np.sqrt(((p[:,1]-p[:,0]-truth[:,1]+truth[:,0])**2).mean()),
                              outcome["slope_per_day"])
    print(json.dumps(dict(count_checks=checked, discrepancy=worst, observed=observed), indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
