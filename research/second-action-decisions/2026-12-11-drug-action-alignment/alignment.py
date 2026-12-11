"""Identify the relative orientation of two pure-drug latent response axes."""

import argparse
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import least_squares

from rectangles import PREFIXES, SUFFIXES, read_assay
from sheets import rows


FLOOR = 50.
SIGN = np.array([1, -1, -1, 1])
TIMES = np.array([p + s for p, s in product(PREFIXES, SUFFIXES)])


def primitive(z, memory, action, days, pars, rho):
    decay = np.exp(-pars[action] * days)
    duration = -np.expm1(-pars[action] * days) / pars[action]
    other = 1 - np.minimum(action, 1)
    same = np.minimum(action, 1)
    ix = np.arange(len(z))
    projection = memory[ix, same] + rho * memory[ix, other]
    norm2 = (memory ** 2).sum(axis=1) + 2 * rho * memory[:, 0] * memory[:, 1]
    rec_duration = -np.expm1(-2 * pars[2] * days) / (2 * pars[2])
    a = action != 2
    term = np.where(a, pars[6 + same] * (projection - 1) * duration, pars[8] * norm2 * rec_duration)
    m = memory * decay[:, None]
    m[ix, same] += np.where(a, 1 - decay, 0)
    return z + pars[3 + action] * days + term, m


def phase(t, r, action, pars):
    y, m = primitive(np.zeros(len(t)), np.zeros((len(t), 2)), action, t, pars, 0)
    return primitive(y, m, np.full(len(t), 2), r, pars, 0)


def forecast(t, r, u, v, a, b, pars, rho, actual_cut=None, change_memory=None):
    y, m = phase(t, r, a, pars)
    if actual_cut is not None:
        y = actual_cut.copy()
    if change_memory == "reset":
        m[:] = 0
    if change_memory == "swap":
        _, m = phase(t, r, 1 - a, pars)
    y, m = primitive(y, m, b, u, pars, rho)
    return primitive(y, m, np.full(len(t), 2), v, pars, rho)[0]


def expand(t, r, u, v, a, b, pars, rho, cut=None):
    # Independent direct formula using the same integrated factors.
    q = -np.expm1(-pars[a] * t)
    first = pars[3 + a] * t - pars[6 + a] * q / pars[a]
    q *= np.exp(-pars[2] * r)
    first += pars[5] * r + pars[8] * (
        (-np.expm1(-pars[a] * t)) ** 2 * (-np.expm1(-2 * pars[2] * r)) / (2 * pars[2]))
    if cut is not None:
        first = cut
    dot = q * np.where(a == b, 1., rho)
    remain = np.exp(-pars[b] * u)
    activated = 1 - remain
    following = pars[3 + b] * u + pars[6 + b] * (dot - 1) * activated / pars[b]
    squared = (remain * q) ** 2 + activated ** 2 + 2 * remain * activated * dot
    tail = pars[5] * v + pars[8] * squared * (-np.expm1(-2 * pars[2] * v)) / (2 * pars[2])
    return first + following + tail


def raw_data(workbook, scale):
    _, end = read_assay(workbook)
    early = {}
    for row in rows(workbook):
        if len(row) < 16 or not row[0]:
            continue
        label = str(row[0])
        if label.strip() == "0 d":
            reference = float(np.mean([float(x) for x in row[1:4]]))
        t = tuple(map(int, re.findall(r"(\d+)\s*d\s*[TR]", label)))
        if 1 <= len(t) <= 2:
            key = t if len(t) == 2 else (t[0], 0)
            val = lambda group: np.nanmean([np.nan if isinstance(x, str) and "*" in x else float(x) for x in group])
            early[key] = np.array([val(row[4:7]), val(row[7:10])])
            if scale == "vehicle":
                early[key] *= 5000. / val(row[1:4])
    assert len(early) == 12 and reference > 0
    vals = np.array([end[tuple(t)][0] for t in TIMES])
    vehicle = np.array([end[tuple(t)][1] for t in TIMES])
    if scale == "vehicle":
        vals = vals / vehicle[:, None, None] * 5000.
        vehicle = np.full_like(vehicle, 5000.)
        reference = 5000.
    return reference, early, vals, vehicle


def log_units(raw, reference):
    return np.log((raw + FLOOR) / (reference + FLOOR))


def raw_units(value, reference):
    return np.maximum(0, (reference + FLOOR) * np.exp(value) - FLOOR)


def fit_pure(early_params, early_y, routes, finals):
    def residual(params):
        pars = np.r_[np.exp(params[:3]), params[3:]]
        cut = phase(*early_params.T, pars)[0]
        pred = forecast(*routes.T, pars, 0.)
        prior = np.r_[params[:3] - np.log(.5), params[3:]]
        return np.r_[(cut - early_y) / np.sqrt(len(cut)), (pred - finals) / np.sqrt(len(pred)), .025 * prior]

    solutions = []
    for rate in (.25, 1., 2.):
        initial = np.r_[np.log([rate] * 3), [-1, -1, 1, 0, 0, 0]]
        result = least_squares(residual, initial, bounds=([-4] * 3 + [-4] * 6, [2] * 3 + [4] * 6),
                               max_nfev=350, ftol=1e-9)
        if result.success:
            solutions.append(result)
    best = min(solutions, key=lambda result: result.cost)
    return np.r_[np.exp(best.x[:3]), best.x[3:]]


def ridge(train, target, test, penalty):
    baseline = train.mean(axis=0)
    y = target.mean()
    x = train - baseline
    coef = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (target - y))
    return y + (test - baseline) @ coef


def direct_features(t, r, u, v, a, b):
    p = np.column_stack([np.ones(len(t)), t / 3, r / 10, t * r / 30, np.sqrt(r / 10)])
    q = np.column_stack([np.ones(len(t)), u / 3, v / 10, u * v / 30, np.sqrt(v / 10)])
    block = []
    for x, y in product((0, 1), repeat=2):
        block.append(np.column_stack([p, q, p[:, 1:3] * q[:, 1:3]]) * ((a == x) & (b == y))[:, None])
    return np.column_stack([p * (a == 0)[:, None], p * (a == 1)[:, None],
                            q * (b == 0)[:, None], q * (b == 1)[:, None], *block])


def first_features(t, r, a):
    x = np.column_stack([np.ones(len(t)), t / 3, r / 10, t * r / 30, np.sqrt(r / 10)])
    return np.column_stack([x * (a == 0)[:, None], x * (a == 1)[:, None]])


def fixed_alignment(y, base, slope):
    denominator = np.dot(slope, slope)
    unconstrained = float(np.dot(slope, y - base) / max(denominator, 1e-15))
    return float(np.clip(unconstrained, -1., 1.)), unconstrained


def fold(clock, routes, target, vehicles, observed_z, early, reference):
    valid = np.any(routes[:, :2] != clock, axis=1)
    training = valid & (routes[:, 4] == routes[:, 5])
    test = ~valid
    y = log_units(target, reference)
    ee = np.array([(t, r, a) for (t, r), v in early.items() if (t, r) != clock for a in (0, 1)])
    ef = np.array([log_units(early[t, r][a], reference) for t, r, a in ee])
    pars = fit_pure(ee, ef, routes[training], y[training])
    t, r, u, v, a, b = routes.T
    base = forecast(t, r, u, v, a, b, pars, 0.)
    upper = forecast(t, r, u, v, a, b, pars, 1.)
    lower = forecast(t, r, u, v, a, b, pars, -1.)
    slope = upper - base
    assert np.max(abs((upper + lower) / 2 - base)) < 1e-12
    assert np.max(abs(slope[a == b])) < 1e-12
    assert np.max(abs(expand(t, r, u, v, a, b, pars, -.43) - (base - .43 * slope))) < 1e-12
    ix = routes[test]
    covariates = direct_features(*routes.T)
    x = first_features(*ee.T)
    prefix = ridge(x, ef, first_features(t, r, a), .1)
    same_prefix = ridge(x, ef, first_features(t, r, b), .1)
    components = ridge(x, ef, first_features(u, v, b), .1)
    pure_after = ridge(covariates[training], y[training], direct_features(t, r, u, v, b, b), .1)
    pred = {"neutral": base[test], "aligned": upper[test], "opposed": lower[test],
            "skip_memory": forecast(*ix.T, pars, 0., change_memory="reset"),
            "swap_memory": forecast(*ix.T, pars, 0., change_memory="swap"),
            "cycle_additive": (prefix + components)[test], "same_suffix_reference": (pure_after + prefix - same_prefix)[test],
            "direct_pure": ridge(covariates[training], y[training], covariates[test], .1)}
    anchor = next(p for p in PREFIXES if p != clock)
    contexts = np.all(routes[:, :4] == (*anchor, 1, 2), axis=1)
    anchor_data = {}
    for label, selected in (("AB", a < b), ("BA", a > b), ("both", a != b)):
        mask = contexts & selected
        assert np.sum(mask) == (2 if label == "both" else 1)
        rho, unbounded = fixed_alignment(y[mask], base[mask], slope[mask])
        pred[f"align_{label}"] = (base + rho * slope)[test]
        pred[f"align_{label}_observe"] = forecast(*ix.T, pars, rho, actual_cut=observed_z[test])
        used = training | mask
        pred[f"direct_{label}"] = ridge(covariates[used], y[used], covariates[test], .1)
        anchor_data[label] = {"rho": rho, "unbounded": unbounded, "fit_slope": slope[mask].tolist()}
    return ({k: raw_units(v, reference) / vehicles[test] for k, v in pred.items()},
            {"alignment": anchor_data, "anchor": list(anchor)}, base[test], slope[test], pars)


def score(truth, wells, estimate):
    choice = np.argmin(estimate.reshape(-1, 2), axis=-1)
    ties = abs(np.diff(estimate.reshape(-1, 2), axis=-1)).ravel() <= 1e-12
    weights = np.eye(2)[choice]
    weights[ties] = .5
    actual = truth.reshape(-1, 2)
    regret = np.sum(weights * actual, axis=1) - actual.min(axis=1)
    residual = estimate - truth
    cut_menus = wells.reshape(-1, 2, 3)
    diff_low = np.nanmin(cut_menus[:, 0], axis=1) - np.nanmax(cut_menus[:, 1], axis=1)
    diff_high = np.nanmax(cut_menus[:, 0], axis=1) - np.nanmin(cut_menus[:, 1], axis=1)
    fav = np.where(diff_low > 0, 1, np.where(diff_high < 0, 0, -1)).reshape(-1, 2)
    reversal = (fav >= 0).all(axis=1) & (fav[:, 0] != fav[:, 1])
    correct = (choice.reshape(-1, 2) == fav).all(axis=1) & ~ties.reshape(-1, 2).any(axis=1)
    return {"endpoint": float(np.sqrt(np.mean(residual ** 2))),
            "double_difference": float(np.sqrt(np.mean((residual.reshape(-1, 4) @ SIGN) ** 2))),
            "action_regret": float(regret.mean()), "reversals_correct": int(np.sum(correct & reversal)),
            "reversals": int(reversal.sum())}, weights.ravel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scale", choices=["raw", "vehicle"], default="raw")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    reference, early, raw, vehicle = raw_data(args.workbook, args.scale)
    routes = np.array([(*p, a, b) for p in TIMES for a, b in product((0, 1), repeat=2)])
    target = np.nanmean(raw, axis=2).ravel()
    vehicles = np.repeat(vehicle, 4)
    observed = np.array([log_units(early[t, r][a], reference) for t, r, _, _, a, _ in routes])
    predictions = {}
    details = {}
    for clock in PREFIXES:
        indices = np.all(routes[:, :2] == clock, axis=1)
        pred, info, base, slope, pars = fold(clock, routes, target, vehicles, observed, early, reference)
        for key, value in pred.items():
            predictions.setdefault(key, np.zeros(len(routes)))[indices] = value
        name = f"days{clock[0]}_gap{clock[1]}"
        details[name] = info
        np.savez_compressed(args.out / f"{name}.npz", route=routes[indices], log_base=base, log_slope=slope, params=pars)
    wells = raw.reshape(-1, 3) / vehicles[:, None]
    relative = target / vehicles
    report, weights = {}, {}
    for key, estimate in predictions.items():
        report[key], weights[key] = score(relative, wells, estimate)
    for key, weight in weights.items():
        delta = weights["direct_both"] - weight
        low, high = np.nanmin(wells, axis=1), np.nanmax(wells, axis=1)
        report[key]["gain_vs_direct_both_bounds"] = [float(np.minimum(low * delta, high * delta).sum() / (len(routes)/2)),
                                                     float(np.maximum(low * delta, high * delta).sum() / (len(routes)/2))]
        report[key]["changed_menus_vs_direct_both"] = int(np.sum(
            np.any(weights[key].reshape(-1, 2) != weights["direct_both"].reshape(-1, 2), axis=1)))
    np.savez_compressed(args.out / "predictions.npz", routes=routes, well=wells, target=relative, **predictions)
    (args.out / "scores.json").write_text(json.dumps({"scores": report, "folds": details}, indent=2) + "\n")


if __name__ == "__main__":
    main()
