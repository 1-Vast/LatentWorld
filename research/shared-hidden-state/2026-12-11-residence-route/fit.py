"""Check if a single hidden residence phase helps held DLA switching routes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares, minimize_scalar

from landscape import DAYS, ROUTES, collapse, direct, encode, fit_generator, gate, get, samples


SWITCHES = ((0, 1), (1, 0))
REG = .003


def lifted(coarse, beta, kind):
    q = np.zeros((2, 5, 5))
    q[:, :4, :4] = coarse
    for a in (0, 1):
        q[a, 0, 1:4] *= np.exp(-beta if kind == "phase" else beta)
        q[a, 4, 1:4] = coarse[a, 0, 1:4] * np.exp(beta)
        q[a, 0, 4] = 1.
    index = np.arange(5)
    q[:, index, index] = 0.
    q[:, index, index] = -q.sum(axis=2)
    return q


def start_state(coarse, prop):
    if prop is None:
        return coarse.copy()
    p = np.r_[coarse, prop * coarse[0]]
    p[0] *= 1 - prop
    return p


def readout(p):
    return collapse(p) if p.shape[-1] == 5 else p


def set_low_ratio(p, ratio):
    x = p.copy()
    total = p[0] + p[4]
    x[[0, 4]] = total * np.array([1 - ratio, ratio])
    return x


def second_fraction(p):
    return p[4] / (p[0] + p[4])


def forecast(p, action, m):
    one = p @ m[action]
    return readout(np.stack([one, one @ m[action]]))


def train_material(hist, day, routes):
    o = np.array([get(hist, day, 3, (0, 0), rep) for rep in "AB"])
    cut = np.array([[get(hist, day, 4, (a, a), rep) for rep in "AB"] for a in (0, 1)])
    successors = np.array([[[get(hist, day, time, r, rep) for rep in "AB"]
                            for r in routes] for time in (5, 6)])
    return o, cut, successors


def errors(q, obs, routes, prop):
    starts, cut, successors = obs
    m = np.stack([expm(a) for a in q])
    x = np.stack([start_state(v, prop) for v in starts])
    pred_cut = np.stack([x @ mat for mat in m])
    lookup = np.array(routes)
    next_x = np.stack([pred_cut[a] @ m[b] for a, b in routes])
    later = np.einsum("rbi,rij->rbj", next_x, m[lookup[:, 1]])
    pred = [pred_cut, next_x, later]
    truth = [cut, successors[0], successors[1]]
    return np.concatenate([((readout(x) - y) / np.sqrt(3 * x.shape[0] * x.shape[1] * 4)).ravel()
                           for x, y in zip(pred, truth)])


def fit_scalar(coarse, obs, routes, prop, kind):
    def score(beta):
        e = errors(lifted(coarse, beta, kind), obs, routes, prop)
        return e @ e + REG * beta * beta

    mesh = np.linspace(-1.5, 1.5, 61)
    i = int(np.argmin([score(b) for b in mesh]))
    bracket = (mesh[max(0, i - 1)], mesh[min(len(mesh) - 1, i + 1)])
    refined = minimize_scalar(score, method="bounded", bounds=bracket, options={"xatol": 1e-9})
    assert refined.success
    beta = min([mesh[i], refined.x], key=score)
    return lifted(coarse, beta, kind), {"beta": float(beta), "train_objective": float(score(beta))}


def refit_coarse(coarse, obs, routes):
    mask = ~np.eye(4, dtype=bool)
    anchor = np.log(np.maximum(coarse[:, mask].ravel(), np.exp(-9)))

    def form(x):
        q = np.zeros_like(coarse)
        q[:, mask] = np.exp(x.reshape(2, -1))
        q -= np.eye(4) * q.sum(axis=2)[..., None]
        return q

    def objective(x):
        return np.r_[errors(form(x), obs, routes, None), np.sqrt(REG / len(x)) * (x - anchor)]

    fit = least_squares(objective, anchor, bounds=(-9.001, 3), max_nfev=150)
    assert fit.success, fit.message
    return form(fit.x), {"train_objective": float(2 * fit.cost)}


def summaries(pred, target, mid, event):
    result = {}
    pos, neg = ROUTES.index(event), ROUTES.index((event[0], event[0]))
    for key, arr in pred.items():
        p = arr[pos]
        obs = target[pos]
        f = p - obs
        truth_diff = obs - target[neg]
        diff = p - arr[neg] - truth_diff
        result[key] = {
            "branch_rmse": np.sqrt(np.mean(diff**2, axis=(0, 2))).tolist(),
            "fact_rmse": np.sqrt(np.mean(f**2, axis=(0, 2))).tolist(),
            "late_change_rmse": float(np.sqrt(np.mean((f[:, 1] - f[:, 0])**2))),
        }
        if key in mid:
            result[key]["cut_rmse"] = float(np.sqrt(np.mean((readout(mid[key][event[0]]) - mid["truth"][event[0]])**2)))
    return result


def evaluate(hist, held, source, event, out):
    routes = tuple(r for r in ROUTES if r != event)
    obs = train_material(hist, source, routes)
    coarse = fit_generator(hist, source, routes)
    constant = fit_generator(hist, source, ((0, 0), (1, 1)))
    flexible, curved = refit_coarse(coarse, obs, routes)
    models = {"coarse": (coarse, None), "constant": (constant, None),
              "coarse_refit": (flexible, None), "phase_tied": (lifted(coarse, 0., "phase"), 0.)}
    parameters = {"coarse_refit": curved}
    for kind in ("phase", "uniform"):
        for f in ((0., .5, 1.) if kind == "phase" else (0.,)):
            label = kind if f == 0. else f"{kind}_init{int(100 * f)}"
            q, record = fit_scalar(coarse, obs, routes, f, kind)
            models[label] = q, f
            parameters[label] = record

    begins, observed_cuts, successors = train_material(hist, held, ROUTES)
    # Observed axes are time, route, replicate, marker.
    truth = successors.transpose(1, 2, 0, 3)
    state = {"truth": observed_cuts}
    starts = {}
    predictions = {}
    extras = {}
    for name, (q, prop) in models.items():
        m = np.stack([expm(g) for g in q])
        start = np.stack([start_state(z, prop) for z in begins])
        cut = np.stack([start @ mat for mat in m])
        starts[name] = start
        state[name] = cut
        predictions[name] = np.stack([[forecast(cut[a, i], b, m) for i in range(2)] for a, b in ROUTES])
        if name != "phase":
            continue

        source_start = np.stack([start_state(z, prop) for z in obs[0]])
        priors = [second_fraction(x) for mat in m for x in source_start @ mat]
        ratio = float(np.mean(priors))
        parameters[name]["source_mean_second_fraction"] = ratio
        replacement = {"phase_clear": np.array([[set_low_ratio(v, ratio) for v in p] for p in cut]),
                       "phase_swap": np.array([[set_low_ratio(v, second_fraction(cut[1-a, i]))
                                                 for i, v in enumerate(cut[a])] for a in (0, 1)]),
                       "phase_updated": np.array([[start_state(observed_cuts[a, i], second_fraction(cut[a, i]))
                                                   for i in range(2)] for a in (0, 1)])}
        for label, values in replacement.items():
            extras[label] = values
            predictions[label] = np.stack([[forecast(values[a, i], b, m) for i in range(2)] for a, b in ROUTES])

    m = np.stack([expm(g) for g in coarse])
    predictions["coarse_updated"] = np.array([[forecast(z, b, m) for z in observed_cuts[a]] for a, b in ROUTES])
    for setting in ("direct", "direct_updated"):
        predictions[setting] = np.array([[direct(hist, source, routes, held, r, rep, setting.endswith("updated"))
                                          for rep in "AB"] for r in ROUTES])
    predictions["retain_D4"] = np.array([[np.stack([z, z]) for z in observed_cuts[a]] for a, b in ROUTES])
    base = ROUTES.index((event[0], event[0]))
    zero = truth.copy()
    zero[ROUTES.index(event)] = zero[base]
    metrics = summaries(predictions, truth, state, event)
    # Zero is a contrast baseline and uses no fitted factual forecasts.
    metrics["zero_branch"] = {"branch_rmse": summaries({"zero": zero}, truth, state, event)["zero"]["branch_rmse"]}
    for arr in predictions.values():
        assert np.min(arr) > -1e-12 and np.max(np.abs(arr.sum(3) - 1)) < 1e-12
    archived = {"truth": truth, "cut_truth": observed_cuts, "routes": np.array(ROUTES),
                "target_route": np.array(event), "train_routes": np.array(routes)}
    for key, (q, _) in models.items():
        archived["Q_" + key] = q
        archived["start_" + key] = starts[key]
        archived["cut_" + key] = state[key]
    archived.update({"pred_" + key: arr for key, arr in predictions.items()})
    archived.update({"cut_" + key: arr for key, arr in extras.items()})
    np.savez_compressed(out, **archived)
    return {"parameters": parameters, "metrics": metrics}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data, receipt = samples(args.source)
    folds = {}
    for held in DAYS:
        source = next(d for d in DAYS if d != held)
        main_gate, split = gate(data, source)
        hist = encode(data, main_gate, split, None)
        for route in SWITCHES:
            name = held + "_" + "".join(map(str, route))
            folds[name] = evaluate(hist, held, source, route, args.out / (name + ".npz"))
    report = {"folds": folds, "input_sha256": {k: v["sha256"] for k, v in receipt.items()}}
    (args.out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
