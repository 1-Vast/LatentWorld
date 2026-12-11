"""Replay equivalent deterministic and stochastic laws on real Jerber RNA snapshots."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from jerber import DIRECTIONS, advance, dataset, empirical, fit, moments, quantiles, score


def probability_flow(state, time, drift, bias, diffusion):
    mean, cov = state
    shape = cov.shape
    identity = np.eye(shape[0])
    if np.linalg.eigvalsh(cov)[0] <= 0:
        raise ValueError("A singular state requires a separately specified score regularization")

    def derivative(t, flat):
        current_cov = advance(state, t, drift, bias, diffusion)[1]
        affine = flat.reshape(shape)
        return (drift[:, None] * affine + diffusion * np.linalg.solve(current_cov, affine)).ravel()

    out = solve_ivp(derivative, (0., time), identity.ravel(), atol=1e-11, rtol=1e-10)
    if not out.success:
        raise RuntimeError(out.message)
    transport = out.y[:, -1].reshape(shape)
    mean_at_time = advance((mean, cov), time, drift, bias, 0.)[0]
    return (mean_at_time, transport @ cov @ transport.T), transport


def same_median_probability(c0, ct, cross):
    v0, vt, vv = [np.einsum("pi,ij,pj->p", DIRECTIONS, a, DIRECTIONS) for a in (c0, ct, cross)]
    corr = np.clip(vv / np.sqrt(v0 * vt), -1., 1.)
    return .5 + np.arcsin(corr) / np.pi


def mean_squares(scores):
    return {k: float(np.sqrt(np.mean([fold[k] ** 2 for fold in scores])))
            for k in scores[0] if k.endswith("_rmse")}


def run(source, historical_path, out):
    historical = json.loads(historical_path.read_text(encoding="utf-8"))
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != historical["source_sha256"]:
        raise ValueError("Jerber source does not match the original result")
    x, split, groups, dt = dataset(source)
    tr, ts = split == "train", split == "test"
    assert historical["counts"] == {name: int(np.sum(split == name)) for name in np.unique(split)}
    train = x[tr].reshape(-1, x.shape[-1])
    center = train.mean(0)
    _, s, v = np.linalg.svd(train - center, full_matrices=False)
    x = (x - center) @ (v[:3].T / (s[:3] / np.sqrt(len(train))))
    m, cov = moments(x)
    params = fit(m[tr], cov[tr], dt[tr], True)
    origin = m[ts, 0], cov[ts, 0]
    final = empirical(x[ts, 2])
    horizon = dt[ts]
    target_groups = groups[ts]
    middle_sde = advance(origin, horizon[:, 0], *params)
    end_sde = advance(middle_sde, horizon[:, 1], *params)
    middle, terminal, transforms, couple_rows = [], [], [], []
    max_error = 0.
    for i, (first, second) in enumerate(horizon):
        start = origin[0][i], origin[1][i]
        mid, first_map = probability_flow(start, first, *params)
        end, second_map = probability_flow(mid, second, *params)
        _, direct_map = probability_flow(start, first + second, *params)
        transport = second_map @ first_map
        np.testing.assert_allclose(transport, direct_map, atol=1e-8, rtol=0.)
        sde_transport = np.diag(np.exp(params[0] * (first + second)))
        start_cov, end_cov = start[1], end[1]
        p_flow = same_median_probability(start_cov, end_cov, start_cov @ transport.T)
        p_sde = same_median_probability(start_cov, end_cov, start_cov @ sde_transport.T)
        couple_rows.append({"held_group": str(target_groups[i]), "sde": p_sde.tolist(), "ode": p_flow.tolist()})
        middle.append(mid)
        terminal.append(end)
        transforms.append((first_map, second_map, direct_map))
        for exact, reconstructed in ((middle_sde, mid), (end_sde, end)):
            max_error = max(max_error, *(float(np.max(abs(u[i] - v))) for u, v in zip(exact, reconstructed)))
    assert max_error < 1e-8
    middle_ode = tuple(np.stack(a) for a in zip(*middle))
    end_ode = tuple(np.stack(a) for a in zip(*terminal))
    c30, c52 = cov[tr, 1].mean(0), cov[tr, 2].mean(0)
    fixed_middle = middle_sde[0], np.broadcast_to(c30, middle_sde[1].shape)
    fixed_endpoint = end_sde[0], np.broadcast_to(c52, end_sde[1].shape)
    swapped = middle_sde[0], np.roll(middle_sde[1], 1, axis=0)
    zero = *params[:2], 0.
    no_diff_mid = advance(origin, horizon[:, 0], *zero)
    methods = {
        "sde_moments": (middle_sde, end_sde),
        "deterministic_probability_flow": (middle_ode, end_ode),
        "fixed_drift_zero_diffusion": (no_diff_mid, advance(no_diff_mid, horizon[:, 1], *zero)),
        "training_covariances_both_ages": (fixed_middle, fixed_endpoint),
        "training_covariance_reset_at_cut": (fixed_middle, advance(fixed_middle, horizon[:, 1], *params)),
        "swap_only_cut_covariance": (swapped, advance(swapped, horizon[:, 1], *params)),
    }
    outcomes = {}
    for name, (cut, future) in methods.items():
        repeated = [score(quantiles(future), quantiles(cut), final, empirical(x[ts, 1, half::2]), target_groups)
                    for half in (0, 1)]
        outcomes[name] = {"aggregate": mean_squares(repeated), "half_fold_scores": repeated}
    original = historical["aggregate"]["diffusive_open"]
    np.testing.assert_allclose([outcomes["sde_moments"]["aggregate"][k] for k in original],
                               list(original.values()), atol=1e-7, rtol=0.)
    diff = np.abs([np.subtract(item["sde"], item["ode"]) for item in couple_rows])
    result = {"source_sha256": digest, "held_groups": list(map(str, target_groups)),
              "max_ode_sde_moment_error": max_error,
              "score": outcomes, "historical_direct": {k: historical["aggregate"][k] for k in
                  ("direct_open", "direct_change_open", "template")},
              "conditional_probability_difference": {"max": float(diff.max()), "mean": float(diff.mean())},
              "conditional_probability_by_group": couple_rows}
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(out / "states.npz", origin_mean=origin[0], origin_covariance=origin[1],
                        cut_mean=middle_ode[0], cut_covariance=middle_ode[1], transforms=np.asarray(transforms),
                        drift=params[0], bias=params[1], diffusion=params[2],
                        final_mean=end_ode[0], final_covariance=end_ode[1], elapsed=horizon)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "historical", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.source, args.historical, args.out)
