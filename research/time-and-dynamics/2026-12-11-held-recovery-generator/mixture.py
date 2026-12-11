"""Evaluate constrained one- and two-component shared population generators."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from generator import make_data, squared_scores
from rectangles import PREFIXES, read_assay


MODES = ("mass1", "diagonal2", "exchange2", "age2")


def setup(params, mode):
    if mode == "mass1":
        return np.array([1.0]), params.reshape(3, 1), np.ones((3, 1, 1)), 0.0
    mixture = 1 / (1 + np.exp(-params[6]))
    generator = np.eye(2)[None] * params[:6].reshape(3, 2, 1)
    if mode == "exchange2":
        generator += params[7] * np.array([[-1, 1], [1, -1]])
    eigenvalues, axes = np.linalg.eigh(generator)
    return np.array([mixture, 1-mixture]), eigenvalues, axes, params[7] if mode == "age2" else 0.0


def evolve(mass, action, duration, start, setup_data):
    _, values, axes, age_rate = setup_data
    tau = duration / 10
    action = np.broadcast_to(action, tau.shape)
    basis = axes[action]
    coordinates = np.einsum("nji,nj->ni", basis, mass)
    coordinates *= np.exp(values[action] * tau[:, None])
    composition = np.einsum("nij,nj->ni", basis, coordinates)
    return composition * np.exp(age_rate * (start/10 + tau/2) * tau)[:, None]


def first_steps(prefixes, model):
    active, recovery, action = prefixes.T
    mass = np.broadcast_to(model[0], (len(active), len(model[0])))
    start = evolve(mass, action, active, np.zeros(len(active)), model)
    return evolve(start, 2, recovery, active, model)


def future_steps(route, ages, state, model):
    origin, active, recovery, action = route.T
    age = ages[origin]
    state = evolve(state[origin], action, active, age, model)
    return evolve(state, 2, recovery, age+active, model)


def fit(mode, prefixes, observed, route, target, train_mid, train_end, ages):
    def residual(params):
        model = setup(params, mode)
        states = first_steps(prefixes, model)
        predictions = future_steps(route[train_end], ages, states, model).sum(1) - 1
        mids = states[train_mid].sum(1) - 1
        return np.r_[(mids-observed[train_mid])/np.sqrt(train_mid.sum()),
                     (predictions-target[train_end])/np.sqrt(train_end.sum())]

    if mode == "mass1":
        initials = [[-2, -2, -0.4]]
    else:
        initials = [[-2, -4, -4, -2, 0, -0.5, 0], [-2, -4, -2, -4, -0.5, 0, 0]]
        if mode != "diagonal2":
            initials = [initial + ([0.1] if mode == "exchange2" else [0]) for initial in initials]
    lower = np.full(len(initials[0]), -8.0)
    upper = np.full(len(initials[0]), 4.0)
    if mode == "exchange2":
        lower[-1] = 0
    fits = [least_squares(residual, initial, bounds=(lower, upper), max_nfev=100, ftol=1e-8)
            for initial in initials]
    return min(fits, key=lambda result: result.cost)


def variants(state, observed_cut, mode):
    total = state.sum(1, keepdims=True)
    mixture = state / total
    yield mode, state
    yield f"{mode}_observed", mixture * (observed_cut[:, None] + 1)
    if state.shape[1] == 2:
        swapped = mixture.reshape(-1, 2, 2)[:, ::-1, :].reshape(-1, 2)
        yield f"{mode}_swap_composition", swapped * total


def summarize(true, pred, observed, predicted_cut, equal_time):
    obs = true.reshape(-1, 4)
    forecast = pred.reshape(-1, 4)
    result = squared_scores(obs, forecast, true-observed, pred-predicted_cut)
    reverse_error = ((forecast[:, 1] - forecast[:, 2]) - (obs[:, 1] - obs[:, 2]))[equal_time]
    result["equal_time_reversal_mse"] = float(np.mean(reverse_error**2))
    return result


def run(prefixes, observed_cut, routes, target, reference, output):
    output.mkdir(parents=True, exist_ok=True)
    ages = prefixes[:, :2].sum(1)
    folds = []
    for clock, recovery in product(PREFIXES, (0, 2, 5, 10)):
        same_mid = (prefixes[:, :2] == clock).all(1)
        same_prefix = same_mid[routes[:, 0]]
        held = (routes[:, 2] == recovery)
        train = ~same_prefix & ~held
        test = same_prefix & held
        future = routes[test]
        indices = future[:, 0]
        equal_time = future[::4, 1] == clock[0]
        outcome = target[test]
        observed = observed_cut[indices]
        filename = "fold_%d_%d_%d.npz" % (*clock, recovery)
        with np.load(reference / filename) as existing:
            assert np.array_equal(existing["evaluation_routes"], future)
            assert np.allclose(existing["target"], outcome)
            predictions = {name: existing[name].copy() for name in ("direct", "direct_observed")}
        for name in ("direct", "direct_observed"):
            predict, cut = predictions[name]
            predictions[f"{name}_floor"] = np.stack((np.maximum(-1, predict), np.maximum(-1, cut)))
        parameters = {}
        for mode in MODES:
            fit_result = fit(mode, prefixes, observed_cut, routes, target, ~same_mid, train, ages)
            model = setup(fit_result.x, mode)
            state = first_steps(prefixes, model)
            parameters[mode] = {"weights": fit_result.x.tolist(), "status": int(fit_result.status),
                                "train_mse_sum": float(2*fit_result.cost)}
            for name, start in variants(state, observed_cut, mode):
                predicted_mass = future_steps(future, ages, start, model).sum(1)
                predictions[name] = np.stack((predicted_mass-1, start[indices].sum(1)-1))
        score = {name: summarize(outcome, pred, observed, cut, equal_time)
                 for name, (pred, cut) in predictions.items()}
        folds.append({"clock": clock, "recovery": recovery, "parameters": parameters, "metrics": score})
        np.savez_compressed(output / filename, routes=future, target=outcome, actual_cut=observed, **predictions)
    summaries = {}
    for level in ["all", 0, 2, 5, 10]:
        subset = [fold for fold in folds if level == "all" or fold["recovery"] == level]
        summary = {}
        for name, metrics in folds[0]["metrics"].items():
            summary[name] = {}
            for key in metrics:
                mean = np.mean([fold["metrics"][name][key] for fold in subset])
                if key.endswith("mse"):
                    summary[name][key.replace("mse", "rmse")] = float(np.sqrt(mean))
                else:
                    summary[name][key] = float(mean)
        summaries[str(level)] = summary
    (output / "scores.json").write_text(json.dumps({"aggregate": summaries, "folds": folds}, indent=2) + "\n",
                                       encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("scalar_reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(*make_data(*read_assay(args.workbook)), args.scalar_reference, args.output)
