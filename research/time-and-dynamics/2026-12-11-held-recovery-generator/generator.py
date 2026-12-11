"""Compare shared clocked laws and direct predictions on jointly held schedules."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from functional import feat, first, ridge
from rectangles import PREFIXES, SUFFIXES, read_assay


MODES = ("affine", "feedback", "age")


def advance(state, action, days, start, params, mode):
    """Integrate with a shared physical step size and a common action field."""
    tau = days / 10
    current = start / 10
    n = max(1, int(np.ceil(np.max(days) * 2)))
    step = tau / n
    bias, rate = params[action], params[3 + action]

    def field(x, t):
        drift = bias + rate * x
        if mode == "feedback":
            return drift + params[6] * np.tanh(3 * x)
        if mode == "age":
            return drift + params[6] * t
        return drift

    for _ in range(n):
        a = field(state, current)
        b = field(state + step * a / 2, current + step / 2)
        c = field(state + step * b / 2, current + step / 2)
        d = field(state + step * c, current + step)
        state = state + step * (a + 2*b + 2*c + d) / 6
        current = current + step
    return state


def predict_cut(prefix, params, mode):
    active, recovery, action = prefix.T
    start = advance(np.zeros(len(prefix)), action, active, np.zeros(len(prefix)), params, mode)
    return advance(start, 2, recovery, active, params, mode)


def query(route, prefix_age, cut, params, mode):
    origin, active, recovery, action = route.T
    age = prefix_age[origin]
    after = advance(cut[origin], action, active, age, params, mode)
    return advance(after, 2, recovery, age + active, params, mode)


def make_data(mid, end):
    prefixes = np.array([(t, r, a) for (t, r), a in product(PREFIXES, (0, 1))])
    cut = np.stack([mid[p] for p in PREFIXES]).ravel()
    routes = []
    outcomes = []
    for index, prefix in enumerate(PREFIXES):
        for active, recover in SUFFIXES:
            raw, vehicle = end[(*prefix, active, recover)]
            for a, b in product((0, 1), repeat=2):
                routes.append((index*2 + a, active, recover, b))
                outcomes.append(np.nanmean(raw[a*2 + b]) / vehicle - 1)
    return prefixes, cut, np.array(routes), np.array(outcomes)


def direct_input(prefix, route):
    features = []
    for origin, active, recovery, action in route:
        t, r, a = prefix[origin]
        features.append(feat((t, r, active, recovery, "AB"[a], "AB"[action], 0), 0, "direct"))
    return np.stack(features)


def update_input(features, route, cut):
    origin, active, recovery, action = route.T
    context = np.column_stack([np.ones(len(route)), active/3, recovery/10])
    measured = np.concatenate([context * (action == a)[:, None] for a in (0, 1)], axis=1)
    return np.column_stack([features, measured * cut[origin, None]])


def optimize(mode, prefixes, ages, cut, route, target, train_mid, train_end):
    initial = np.array([-1, -1, 0, 0, 0, 0] + ([0] if mode != "affine" else []), dtype=float)

    def residual(params):
        state = predict_cut(prefixes, params, mode)
        final = query(route[train_end], ages, state, params, mode)
        return np.r_[(state[train_mid] - cut[train_mid]) / np.sqrt(train_mid.sum()),
                     (final - target[train_end]) / np.sqrt(train_end.sum())]

    return least_squares(residual, initial, bounds=(-6, 6), max_nfev=100, ftol=1e-7)


def squared_scores(true, predicted, true_change, predicted_change):
    e = predicted - true
    interaction = e[:, 0] - e[:, 1] - e[:, 2] + e[:, 3]
    # Two real suffix outcomes per history. At exact ties, average the two outcomes.
    factual, forecast = true.reshape(-1, 2), predicted.reshape(-1, 2)
    higher = np.sign(forecast[:, 0] - forecast[:, 1])
    delta = factual[:, 0] - factual[:, 1]
    return {"endpoint_mse": float(np.mean(e**2)),
            "future_change_mse": float(np.mean((predicted_change - true_change)**2)),
            "double_difference_mse": float(np.mean(interaction**2)),
            "action_regret": float(np.mean((np.abs(delta) - higher*delta)/2)),
            "below_assay_floor_fraction": float(np.mean(predicted < -1))}


def evaluate(prefixes, observed_cut, routes, target, out):
    out.mkdir(parents=True, exist_ok=True)
    ages = prefixes[:, :2].sum(1)
    observed_change = target - observed_cut[routes[:, 0]]
    direct = direct_input(prefixes, routes)
    direct_update = update_input(direct, routes, observed_cut)
    prefix_x = [first(t, r, "AB"[a]) for t, r, a in prefixes]
    evaluation = []
    for clock, recovery in product(PREFIXES, (0, 2, 5, 10)):
        same_mid = (prefixes[:, :2] == clock).all(1)
        same_prefix = same_mid[routes[:, 0]]
        train = ~same_prefix & (routes[:, 2] != recovery)
        test = same_prefix & (routes[:, 2] == recovery)
        future = routes[test]
        indices = future[:, 0]
        mid_mask = ~same_mid
        assert (train.sum(), test.sum(), mid_mask.sum()) == (288, 12, 16)
        midpoint = ridge(np.asarray(prefix_x)[mid_mask], observed_cut[mid_mask])
        direct_cut = np.array([midpoint(prefix_x[i]) for i in indices])
        direct_predict = ridge(direct[train], target[train])
        observed_predict = ridge(direct_update[train], target[train])
        forecasts = {"direct": (np.array([direct_predict(x) for x in direct[test]]), direct_cut),
                     "direct_observed": (np.array([observed_predict(x) for x in direct_update[test]]),
                                         observed_cut[indices])}
        parameters = {}
        for mode in MODES:
            fitted = optimize(mode, prefixes, ages, observed_cut, routes, target, mid_mask, train)
            parameter = fitted.x
            state = predict_cut(prefixes, parameter, mode)
            parameters[mode] = {"weights": parameter.tolist(), "status": int(fitted.status),
                                "train_mse_sum": float(2*fitted.cost)}
            variants = {mode: state, f"{mode}_observed": observed_cut}
            if mode == "affine":
                variants["affine_swap"] = state.reshape(-1, 2)[:, ::-1].ravel()
                variants["affine_common"] = np.repeat(state.reshape(-1, 2).mean(1), 2)
            for name, cut in variants.items():
                forecasts[name] = (query(future, ages, cut, parameter, mode), cut[indices])
        result = {name: squared_scores(target[test].reshape(-1, 4), pred.reshape(-1, 4),
                                       observed_change[test], pred - cut)
                  for name, (pred, cut) in forecasts.items()}
        dd = target[test].reshape(-1, 4) @ np.array([1, -1, -1, 1])
        evaluation.append({"prefix": clock, "recovery": recovery, "metrics": result,
                           "zero_dd_mse": float(np.mean(dd**2)), "parameters": parameters})
        np.savez_compressed(out / f"fold_{clock[0]}_{clock[1]}_{recovery}.npz",
                            evaluation_routes=future, target=target[test], actual_cut=observed_cut[indices],
                            **{name: np.stack(data) for name, data in forecasts.items()})
    aggregates = {}
    for level in ["all", 0, 2, 5, 10]:
        folds = [f for f in evaluation if level == "all" or f["recovery"] == level]
        output = {name: {key.replace("mse", "rmse"): float(np.sqrt(np.mean([
            f["metrics"][name][key] for f in folds
        ]))) if key.endswith("mse") else float(np.mean([f["metrics"][name][key] for f in folds]))
                         for key in evaluation[0]["metrics"][name]}
                  for name in evaluation[0]["metrics"]}
        output["zero_double_difference_rmse"] = float(np.sqrt(np.mean([f["zero_dd_mse"] for f in folds])))
        aggregates[str(level)] = output
    (out / "scores.json").write_text(json.dumps({"aggregate": aggregates, "folds": evaluation}, indent=2) + "\n",
                                    encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(*make_data(*read_assay(args.workbook)), args.output)
