"""Compare positive state compression objectives with the same learned SAG kernels."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.optimize import linprog, minimize

from landscape import DAYS, ROUTES, fit_generator, gate, get, samples


ATOMS = np.arange(16)
BITS = ((ATOMS[:, None] >> np.arange(4)) & 1).astype(float)
PRIMARY = np.eye(4)[ATOMS % 4]
HELD = BITS[:, [0, 1, 2]] * BITS[:, [2, 3, 3]]
GEOMETRY = BITS


def histograms(data, thresholds):
    hist = {}
    for key, cells in data.items():
        counts = np.bincount((cells > thresholds) @ (1 << np.arange(4)), minlength=16)
        hist[key] = counts / len(cells)
    return hist


def fit_joint(hist, day, routes):
    pairs = {0: [], 1: []}
    for action in (0, 1):
        for rep in "AB":
            route = (action, action)
            pairs[action].append((get(hist, day, 3, route, rep), get(hist, day, 4, route, rep)))
    for route in routes:
        for rep in "AB":
            for stage in (4, 5):
                pairs[route[1]].append((get(hist, day, stage, route, rep),
                                        get(hist, day, stage + 1, route, rep)))
    origin = np.repeat(ATOMS, 4)
    target = origin ^ np.tile(1 << np.arange(4), len(ATOMS))
    generators = []
    for action in (0, 1):
        x, y = map(np.stack, zip(*pairs[action]))

        def make_q(rates):
            q = np.zeros((16, 16))
            q[origin, target] = rates
            q[ATOMS, ATOMS] = -q.sum(axis=1)
            return q

        def loss(rates):
            q = make_q(rates)
            residual = x @ expm(q) - y
            grad = expm_frechet(q.T, 2 * x.T @ residual / len(x), compute_expm=False)
            penalty = rates - 0.06
            return (np.sum(residual**2) / len(x) + 0.004 * (penalty @ penalty),
                    grad[origin, target] - grad[origin, origin] + 0.008 * penalty)

        result = minimize(loss, np.full(len(origin), 0.06), jac=True, method="L-BFGS-B",
                          bounds=[(0, 2)] * len(origin), options={"ftol": 1e-12, "maxiter": 600})
        assert result.success, result.message
        generators.append(make_q(result.x))
    return np.stack(generators)


def squared_weights(rows, goal):
    def objective(w):
        error = w @ rows - goal
        return error @ error, 2 * (rows @ error)

    start = np.full(len(rows), 1 / len(rows))
    result = minimize(objective, start, jac=True, method="SLSQP", bounds=[(0, 1)] * len(rows),
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                                   "jac": lambda w: np.ones_like(w)}, options={"ftol": 1e-12})
    assert result.success, result.message
    return result.x, result.fun


def select_support(p, features, budget):
    support = []
    goal = p @ features
    for _ in range(budget):
        best = min((squared_weights(features[support + [i]], goal)[1], i)
                   for i in ATOMS if p[i] > 1e-14 and i not in support)
        support.append(best[1])
    return np.array(support)


def compress(p, features, support, objective):
    goal = p @ features
    rows = features[support]
    if objective == "balanced":
        result = linprog(np.r_[np.zeros(len(support)), 1],
                         A_ub=np.column_stack([np.concatenate([rows.T, -rows.T]),
                                               -np.ones(2 * len(goal))]),
                         b_ub=np.r_[goal, -goal], A_eq=[np.r_[np.ones(len(support)), 0]],
                         b_eq=[1], bounds=(0, None), method="highs")
        assert result.success, result.message
        w = result.x[:-1]
        assert np.isclose(np.max(np.abs(w @ rows - goal)), result.fun, atol=1e-7)
    else:
        w, _ = squared_weights(rows, goal)
    assert np.isclose(w.sum(), 1) and min(w) >= -1e-12
    return support, w


def direct(hist, source, routes, start, plan, stage):
    def features(p, r):
        a, b = r
        return np.r_[p, a, b, a * p, b * p]

    train = [(features(get(hist, source, stage, r, rep), r),
              np.stack([get(hist, source, t, r, rep) for t in (5, 6)]).ravel())
             for r in routes for rep in "AB"]
    x, y = map(np.stack, zip(*train))
    design = x - x.mean(0)
    coefficients = np.linalg.solve(design.T @ design + 0.08 * np.eye(x.shape[1]),
                                   design.T @ (y - y.mean(0)))
    proposal = ((features(start, plan) - x.mean(0)) @ coefficients + y.mean(0)).reshape(2, -1)
    proposal = np.maximum(proposal, 1e-12)
    return proposal / proposal.sum(axis=1, keepdims=True)


def measure(pairs, reader):
    switched, same, true_switch, true_same, predicted_cut, observed_cut = pairs
    squared = lambda a: float(np.mean(a**2))
    return {"branch": squared(((switched - same) - (true_switch - true_same)) @ reader),
            "from_cut_change": (None if predicted_cut is None else
                                squared(((switched - predicted_cut) -
                                         (true_switch - observed_cut)) @ reader)),
            "D5_to_D6": squared(((switched[1] - switched[0]) -
                                  (true_switch[1] - true_switch[0])) @ reader),
            "D6_branch": squared(((switched[-1] - same[-1]) -
                                   (true_switch[-1] - true_same[-1])) @ reader)}


def analyze(data, out):
    summary = {}
    for day in DAYS:
        source = next(d for d in DAYS if d != day)
        thresholds = np.concatenate(gate(data, source))
        hist = histograms(data, thresholds)
        coarse = {key: value @ PRIMARY for key, value in hist.items()}
        for first in (0, 1):
            sw, co = (first, 1 - first), (first, first)
            routes = [r for r in ROUTES if r != sw]
            q = fit_joint(hist, source, routes)
            p = np.stack([expm(m) for m in q])
            q4 = fit_generator(coarse, source, routes)
            p4 = np.stack([expm(m) for m in q4])
            assert np.all(p >= 0) and np.allclose(p.sum(axis=-1), 1)
            single = [m @ PRIMARY for m in p]
            double = [m @ m @ PRIMARY for m in p]
            cut_levels = np.column_stack([PRIMARY, *single, *double])
            cut_full = np.column_stack([cut_levels, single[1] - single[0], double[1] - double[0]])
            # D5 has physical one-day continuations for both primitive actions.
            # There is no second-switch protocol or D7 target in this assay.
            mid_levels = np.column_stack([PRIMARY, *single])
            mid_full = np.column_stack([mid_levels, single[1] - single[0]])
            slope = np.linalg.svd(np.vstack([get(hist, source, 4, r, rep)
                                             for r in ((0, 0), (1, 1)) for rep in "AB"]),
                                  full_matrices=False)[1]
            arrays = {"q": q, "q4": q4, "thresholds": thresholds,
                      "features_D4": cut_full, "features_D5": mid_full}
            rows = {}
            for rep in "AB":
                start, measured = (get(hist, day, t, sw, rep) for t in (3, 4))
                cut = start @ p[first]
                truth = [np.stack([get(hist, day, t, route, rep) for t in (5, 6)])
                         for route in (sw, co)]
                for mode in ("open", "observed"):
                    base = cut if mode == "open" else measured
                    cut_states = {"zero": base, "ridge": measured if mode == "observed" else None}

                    def run(method, budget=0):
                        def save(z, levels, full):
                            if not budget:
                                return ATOMS, z
                            selection_features = GEOMETRY if method == "geometry" else levels
                            support = select_support(z, selection_features, budget)
                            features = {"geometry": GEOMETRY, "mean": levels}.get(method, full)
                            return compress(z, features, support, method)

                        cached = save(base, cut_levels, cut_full)
                        name = f"{method}{budget}" if budget else method
                        cut_states[name] = np.bincount(cached[0], weights=cached[1], minlength=16)
                        arrays[f"{rep}_{mode}_{method}{budget}_cut_index"] = cached[0]
                        arrays[f"{rep}_{mode}_{method}{budget}_cut_weight"] = cached[1]
                        predictions = []
                        for _, action in (sw, co):
                            i, w = cached
                            i, w = save(w @ p[action][i], mid_levels, mid_full)
                            mid = np.bincount(i, weights=w, minlength=16)
                            predictions.append(np.stack([mid, w @ p[action][i]]))
                        return predictions

                    models = {"dense": run("dense"), "ridge": [direct(hist, source, routes,
                              start if mode == "open" else measured, route,
                              3 if mode == "open" else 4) for route in (sw, co)]}
                    coarse_cut = (start @ PRIMARY) @ p4[first] if mode == "open" else measured @ PRIMARY
                    four = [np.stack([coarse_cut @ p4[a], coarse_cut @ p4[a] @ p4[a]])
                            for _, a in (sw, co)]
                    for budget in (4, 8):
                        for method in ("geometry", "mean", "mean_contrast", "balanced"):
                            models[f"{method}{budget}"] = run(method, budget)
                    models["zero"] = [models["dense"][1]] * 2
                    if mode == "open":
                        for tag, z in (("skip", start), ("swap", start @ p[1 - first])):
                            models[tag] = [np.stack([z @ p[a], z @ p[a] @ p[a]]) for _, a in (sw, co)]
                            cut_states[tag] = z
                    key = f"{rep}_{mode}"
                    arrays[key + "_truth"] = np.stack(truth)
                    rows[key] = {}
                    for name, (yes, no) in models.items():
                        arrays[f"{key}_{name}"] = np.stack([yes, no])
                        pairs = (yes, no, *truth, cut_states[name], measured)
                        dense = models["dense"]
                        rows[key][name] = dict(
                            primary=measure(pairs, PRIMARY), held=measure(pairs, HELD),
                            dense_gap=float(np.mean((((yes - no) - (dense[0] - dense[1])) @ PRIMARY)**2)))
                    arrays[f"{key}_four"] = np.stack(four)
                    rows[key]["four"] = {"primary": measure((*four, *(v @ PRIMARY for v in truth),
                                                             coarse_cut, measured @ PRIMARY), np.eye(4))}
            tag = day + "_" + "".join(map(str, sw))
            np.savez_compressed(out / f"{tag}.npz", **arrays)
            summary[tag] = {"rows": rows, "training_cut_singular_values": slope.tolist()}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data, receipt = samples(args.source)
    report = analyze(data, args.output)
    (args.output / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "source_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
