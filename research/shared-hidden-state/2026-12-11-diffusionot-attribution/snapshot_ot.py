"""Fit shared continuous Gaussian dynamics directly to unpaired W2 snapshot losses."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

from cuomo import EXPECTED
from jerber import advance, dataset, empirical, fit, moments, projection, quantiles, score


def gaussian_loss(target):
    mean, cov = target
    eigenvalues, axes = np.linalg.eigh(cov)
    root = (axes * np.sqrt(np.maximum(eigenvalues, 0))[..., None, :]) @ axes.swapaxes(-1, -2)
    target_trace = np.trace(cov, axis1=-1, axis2=-2)

    def calculate(state):
        m, c = state
        eigen = np.linalg.eigvalsh(root @ c @ root)
        squared = np.sum((m - mean) ** 2, axis=-1)
        distance = squared + np.trace(c, axis1=-1, axis2=-2) + target_trace - 2 * np.sqrt(eigen.clip(0)).sum(-1)
        return float(np.mean(distance))

    return calculate


def projected_loss(target):
    stored = projection(target)

    def calculate(state):
        return sum(float(np.mean((a - b) ** 2)) for a, b in zip(projection(state), stored))

    return calculate


def fit_generator(means, cov, time, start, diffuse, loss, with_rollout):
    endpoint = loss((means[:, 1:], cov[:, 1:]))
    long_endpoint = loss((means[:, 2], cov[:, 2]))
    adjacency = means[:, :-1], cov[:, :-1]
    beginning = means[:, 0], cov[:, 0]

    def params(w):
        return w[:3], w[3:6], w[6] if diffuse else 0.

    def objective(w):
        weight = 1 / 3 if with_rollout else 0.
        local = endpoint(advance(adjacency, time, *params(w)))
        if not with_rollout:
            return local
        middle = advance(beginning, time[:, 0], *params(w))
        final = advance(middle, time[:, 1], *params(w))
        return (1 - weight) * local + weight * long_endpoint(final)

    initial = np.r_[start[0], start[1], [start[2]] if diffuse else []]
    bounds = [(-2., 1.)] * 3 + [(-8., 8.)] * 3 + ([(0., 4.)] if diffuse else [])
    outcome = minimize(objective, initial, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 120, "ftol": 1e-10})
    if not outcome.success:
        raise RuntimeError(outcome.message)
    return params(outcome.x), {"initial_objective": float(objective(initial)), "final_objective": float(outcome.fun)}


def setup(jerber_path, cuomo_path, reference):
    assert sha256(jerber_path.read_bytes()).hexdigest() == reference["source_sha256"]
    assert sha256(cuomo_path.read_bytes()).hexdigest() == EXPECTED
    with np.load(cuomo_path, allow_pickle=False) as panel:
        cuomo = panel["draws"], panel["labels"], panel["unit"], np.ones((len(panel["draws"]), 2))
    return {"Jerber": dataset(jerber_path), "Cuomo": cuomo}


def evaluate(xs, split, groups, time):
    tr, te = split == "train", split == "test"
    training = xs[tr].reshape(-1, xs.shape[-1]).astype(float)
    center = training.mean(0)
    _, singular, axes = np.linalg.svd(training - center, full_matrices=False)
    x = (xs - center) @ (axes[:3].T / (singular[:3] / np.sqrt(len(training))))
    m, c = moments(x)
    start = m[te, 0], c[te, 0]
    actual_end = empirical(x[te, 2])
    half_cut = [empirical(x[te, 1, h::2]) for h in (0, 1)]
    report, archived = {}, {}
    for name, diffuse in (("deterministic", False), ("diffusive", True)):
        parent = fit(m[tr], c[tr], time[tr], diffuse)
        train = m[tr], c[tr], time[tr], parent, diffuse
        local = {"moments": (parent, {}),
                 "moments_rollout": fit_generator(*train, projected_loss, True),
                 "ot_adjacent": fit_generator(*train, gaussian_loss, False),
                 "ot_rollout": fit_generator(*train, gaussian_loss, True)}
        for method, (params, optimization) in local.items():
            cut = advance(start, time[te, 0], *params)
            final = advance(cut, time[te, 1], *params)
            exact = advance(start, time[te].sum(1), *params)
            for a, b in zip(final, exact):
                np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
            qc, qf = quantiles(cut), quantiles(final)
            half_scores = [score(qf, qc, actual_end, observed, groups[te]) for observed in half_cut]
            tag = name + "_" + method
            report[tag] = {"aggregate": {k: float(np.sqrt(np.mean([z[k] ** 2 for z in half_scores])))
                           for k in half_scores[0] if k.endswith("_rmse")},
                           "held_groups": np.unique(groups[te]).tolist(), "half_scores": half_scores,
                           "fit": optimization, "diffusion": float(params[2])}
            archived.update({tag+"_cut_mean": cut[0], tag+"_cut_cov": cut[1],
                             tag+"_final_mean": final[0], tag+"_final_cov": final[1],
                             tag+"_parameters": np.r_[params[0], params[1], params[2]]})
    return report, archived


def main(jerber_path, cuomo_path, reference_path, out):
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, data in setup(jerber_path, cuomo_path, reference).items():
        report, archived = evaluate(*data)
        summary[name] = report
        np.savez_compressed(out / (name.lower() + "_states.npz"), **archived)
    (out / "scores.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
