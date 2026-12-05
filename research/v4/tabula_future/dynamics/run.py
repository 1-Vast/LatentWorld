"""Population forecast identification and finite-count experiments."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog, minimize
from scipy.stats import t


SHARED = np.array([[.20, .20, .60], [.25, .55, .20], [.62, .30, .08]])
SHIFT = np.array([[.72, .22, .06], [.06, .78, .16], [.65, .05, .30]])
QUERIES = np.array([[.75, .25, 0], [.15, .20, .65]])
DEPTHS = (256, 16384)
SEEDS = range(411, 427)
HORIZONS = (1, 2, 3)


def profiles(design):
    weights = np.linspace(0.0, 1.0, 9)
    if design == "edge":
        return np.column_stack((weights, 1 - weights, np.zeros_like(weights)))
    interior = list(itertools.permutations([.65, .25, .10]))
    return np.vstack([np.eye(3), interior])


def snapshot(rng, composition, depth):
    return np.vstack([rng.multinomial(depth, row) for row in composition]) / depth


def tv(a, b):
    return .5 * np.abs(a - b).sum(axis=-1)


def fit_kernel(x, y):
    """Stochastic least squares, starting each unidentified row at uniform."""
    k = x.shape[1]
    equal = np.kron(np.eye(k), np.ones(k))

    def loss(flat):
        residual = x @ flat.reshape(k, k) - y
        return .5 * (residual**2).sum(), (x.T @ residual).ravel()

    result = minimize(loss, np.full(k * k, 1 / k), jac=True, method="SLSQP",
                      bounds=[(0, 1)] * (k * k),
                      constraints={"type": "eq", "fun": lambda flat: equal @ flat - 1,
                                   "jac": lambda flat: equal},
                      options={"ftol": 1e-13, "maxiter": 250})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.reshape(k, k)


class CompatibleKernels:
    """All stochastic kernels with coordinate residual at most `slack`."""

    def __init__(self, x, y, slack):
        self.k = x.shape[1]
        x_design = np.kron(x, np.eye(self.k))
        self.constraints = dict(
            A_ub=np.vstack([x_design, -x_design]),
            b_ub=np.concatenate([y.ravel() + slack, -y.ravel() + slack]),
            A_eq=np.kron(np.eye(self.k), np.ones(self.k)), b_eq=np.ones(self.k),
            bounds=(0, 1), method="highs")
        status = linprog(np.zeros(self.k**2), **self.constraints).status
        if status not in (0, 2):
            raise RuntimeError(f"LP feasibility status {status}")
        self.feasible = status == 0

    def one_step(self, p):
        objectives = np.kron(p, np.eye(self.k))
        lo, hi = [], []
        for obj in objectives:
            bottom = linprog(obj, **self.constraints)
            top = linprog(-obj, **self.constraints)
            if not (bottom.success and top.success):
                raise RuntimeError((bottom.message, top.message))
            lo.append(bottom.fun)
            hi.append(-top.fun)
        return np.array(lo), np.array(hi)

    def forecast(self, source, source_tv, point, horizons=HORIZONS):
        """Coordinate outer bounds. The TV identity used here needs three states."""
        assert self.feasible and self.k == 3 and horizons == tuple(range(1, len(horizons) + 1))
        p, radius = source.copy(), source_tv
        rows = []
        for step in horizons:
            lo, hi = self.one_step(p)
            p = p @ point
            rows.append((p.copy(), np.maximum(0, lo - radius), np.minimum(1, hi + radius)))
            one_step_tv = np.maximum(p - lo, hi - p).max()
            radius = min(1.0, radius + max(0.0, one_step_tv))
        return rows


def observations_radius(depth, n_tables, k=3):
    return math.sqrt(math.log(2 * n_tables * k / .05) / (2 * depth))


def exact_checks():
    x, q = profiles("edge"), QUERIES[0]
    a, b = SHARED.copy(), SHARED.copy()
    a[2], b[2] = [1, 0, 0], [0, 0, 1]
    assert np.allclose(x @ a, x @ b) and np.allclose(q @ a, q @ b)
    assert np.isclose((q @ b @ b - q @ a @ a)[2], .5)
    found = {}
    stable = SHARED.copy()
    stable[:2] = [[.70, .30, 0], [.25, .75, 0]]
    for name, train, truth in (("escape", x, SHARED), ("invariant", x, stable),
                               ("covered", profiles("full"), SHARED)):
        region = CompatibleKernels(train, train @ truth, 0)
        point = fit_kernel(train, train @ truth)
        bounds = region.forecast(q, 0, point)
        third = [[float(low[2]), float(high[2])] for _, low, high in bounds]
        if name == "escape":
            np.testing.assert_allclose(third[:2], [[.5, .5], [.185, .685]], atol=3e-6)
        else:
            np.testing.assert_allclose([hi - lo for lo, hi in third], 0, atol=3e-6)
        found[name] = {"historical_rank": int(np.linalg.matrix_rank(train)),
                       "third_state_bounds": third}
    grid = np.linspace(0, 1, 101)
    grid_values = [np.linalg.matrix_power(np.array([[0, 1], [w, 1 - w]]), 3)[0, 0]
                   for w in grid]
    np.testing.assert_allclose([min(grid_values), max(grid_values)], [0, .25])
    found["time_homogeneity"] = {"fixed_parameter_three_steps": [0, .25],
                                 "fresh_parameter_each_step": [0, 1]}
    found["witness_matrices"] = [a.tolist(), b.tolist()]
    return found


def panel_intervals():
    rows, fits = [], []
    for design_no, design in enumerate(("edge", "full")):
        x_true = profiles(design)
        for depth, seed in itertools.product(DEPTHS, SEEDS):
            rng = np.random.default_rng([seed, depth, design_no, 1])
            x = snapshot(rng, x_true, depth)
            y = snapshot(rng, x_true @ SHARED, depth)
            q_seen = snapshot(rng, QUERIES, depth)
            radius = observations_radius(depth, 2 * len(x) + len(q_seen))
            point = fit_kernel(x, y)
            region = CompatibleKernels(x, y, 2 * radius)
            truth_in_region = np.max(np.abs(x @ SHARED - y)) <= 2 * radius + 1e-10
            covered = []
            if region.feasible:
                for tag, q, measured in zip(("edge", "interior"), QUERIES, q_seen):
                    path = region.forecast(measured, radius, point)
                    for h, (pred, lo, hi) in zip(HORIZONS, path):
                        truth = q @ np.linalg.matrix_power(SHARED, h)
                        hit = (lo <= truth + 1e-9) & (hi >= truth - 1e-9)
                        covered.extend(hit.tolist())
                        for j in range(3):
                            rows.append(dict(design=design, depth=depth, seed=seed, query=tag,
                                             horizon=h, state=j + 1, truth=truth[j], point=pred[j],
                                             lower=lo[j], upper=hi[j], covered=int(hit[j])))
            fits.append(dict(design=design, depth=depth, seed=seed, feasible=int(region.feasible),
                             shared_truth_in_region=int(truth_in_region),
                             simultaneous_coverage=int(bool(covered) and all(covered))))
    return rows, fits


def point_comparison():
    rows, fits = [], []
    for regime, depth, seed in itertools.product(("shared", "shift"), DEPTHS, SEEDS):
        rng = np.random.default_rng([seed, depth, 2])
        stages = [SHARED] * 3 if regime == "shared" else [SHARED, SHIFT, SHIFT]
        history = [profiles("full")]
        query_truth = [np.random.default_rng([seed, 3]).dirichlet([1.4] * 3, 12)]
        for kernel in stages:
            history.append(history[-1] @ kernel)
            query_truth.append(query_truth[-1] @ kernel)
        query = snapshot(rng, query_truth[0], depth)
        train = [snapshot(rng, level, depth) for level in history]
        x, y = np.vstack(train[:-1]), np.vstack(train[1:])
        pooled = fit_kernel(x, y)
        adjacent = [fit_kernel(a, b) for a, b in zip(train[:-1], train[1:])]
        radius = observations_radius(depth, 4 * len(train[0]))
        region = CompatibleKernels(x, y, 2 * radius)
        fits.append(dict(regime=regime, depth=depth, seed=seed,
                         homogeneous_law_compatible=int(region.feasible)))
        stage_pred = query
        for h in HORIZONS:
            stage_pred = stage_pred @ adjacent[h - 1]
            direct = fit_kernel(train[0], train[h])
            all_lag = fit_kernel(np.vstack(train[:-h]), np.vstack(train[h:]))
            predicted = {"shared": query @ np.linalg.matrix_power(pooled, h),
                         "stage_specific": stage_pred, "direct_stage0": query @ direct,
                         "direct_pooled_lag": query @ all_lag, "persistence": query}
            for method, estimates in predicted.items():
                for unit, error in enumerate(tv(estimates, query_truth[h])):
                    rows.append(dict(regime=regime, depth=depth, seed=seed, group=unit,
                                     horizon=h, method=method, tv=float(error)))
    return rows, fits


def average(rows, key, **where):
    return float(np.mean([r[key] for r in rows if all(r[k] == v for k, v in where.items())]))


def paired_ci(diffs):
    values = np.array(diffs)
    error = t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return [float(values.mean()), float(values.mean() - error), float(values.mean() + error)]


def summarize(intervals, interval_fits, point_rows, point_fits):
    interval_summary = []
    for design, depth in itertools.product(("edge", "full"), DEPTHS):
        fitted = [r for r in interval_fits if r["design"] == design and r["depth"] == depth]
        cell = {"design": design, "depth": depth, "repeats": len(fitted)}
        for k in ("feasible", "shared_truth_in_region", "simultaneous_coverage"):
            cell[k] = sum(row[k] for row in fitted)
        for query in ("edge", "interior"):
            for h in HORIZONS:
                group = [r for r in intervals if r["design"] == design and r["depth"] == depth
                         and r["query"] == query and r["horizon"] == h and r["state"] == 3]
                cell[f"{query}_h{h}_state3_width"] = float(np.mean([r["upper"] - r["lower"] for r in group]))
        interval_summary.append(cell)
    points, deltas = [], []
    for regime, depth in itertools.product(("shared", "shift"), DEPTHS):
        fits = [r for r in point_fits if r["regime"] == regime and r["depth"] == depth]
        filtered = [r for r in point_rows if r["regime"] == regime and r["depth"] == depth]
        for h in HORIZONS:
            step = [r for r in filtered if r["horizon"] == h]
            points.append(dict(regime=regime, depth=depth, horizon=h,
                               compatible_repeats=sum(r["homogeneous_law_compatible"] for r in fits),
                               tv={name: average(step, "tv", method=name) for name in
                                   ("shared", "stage_specific", "direct_stage0", "direct_pooled_lag", "persistence")}))
            diffs = [average(step, "tv", method="shared", seed=seed)
                     - average(step, "tv", method="direct_stage0", seed=seed) for seed in SEEDS]
            deltas.append(dict(regime=regime, depth=depth, horizon=h,
                               shared_minus_direct_stage0_tv_mean_low_high=paired_ci(diffs)))
    return {"interval_experiment": interval_summary, "point_experiment": points,
            "paired_95_percent_t_intervals_across_replicates": deltas}


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    exact = exact_checks()
    intervals, interval_fits = panel_intervals()
    scores, point_fits = point_comparison()
    summaries = summarize(intervals, interval_fits, scores, point_fits)
    raw = {"intervals.csv": intervals, "interval_fits.csv": interval_fits,
           "test_scores.csv": scores, "point_fits.csv": point_fits}
    for name, rows in raw.items():
        save_csv(out / name, rows)
    base = Path(__file__).resolve().parent
    receipt = dict(exact=exact, **summaries, counts={name: len(rows) for name, rows in raw.items()},
                   python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                   sha256={name: sha256(out / name) for name in raw},
                   code_sha256=sha256(Path(__file__)), protocol_sha256=sha256(base / "PROTOCOL.md"))
    (out / "result.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt["counts"]))


if __name__ == "__main__":
    main()
