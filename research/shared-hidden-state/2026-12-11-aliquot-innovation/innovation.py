"""Measure which same-cut observations can improve a saved RNA state."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from aliquot import direct, panel, ridge
from atlas_forecast import load, rank8, stage_residual
from natural_kernel import balance

ROOT = Path("/root/autodl-tmp")
EDGES = ROOT / "lcw_corpora_20261204/large/temporal/edges.npz"
ATLAS = ROOT / "lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz"
PENALTIES = (.0001, .001, .01, .1, 1., 10., 100.)


def windows(meta):
    study, pool, donor, split, source, target, traj, time, hours = meta.values()
    lookup = {(t, s): k for k, (t, s) in enumerate(zip(traj, source))}
    assert len(lookup) == len(source)
    rows = []
    for i, (tr, dest) in enumerate(zip(traj, target)):
        j = lookup.get((tr, dest))
        if j is None:
            continue
        k = lookup.get((tr, target[j]))
        rows.append((i, j, j))
        if k is not None:
            rows.append((i, j, k))
    i, j, k = np.array(rows).T
    for x in (study, pool, donor, split):
        np.testing.assert_array_equal(x[i], x[j])
        np.testing.assert_array_equal(x[j], x[k])
    np.testing.assert_array_equal(time[i] + hours[i], time[j])
    return i, j, k


def weighted_mse(errors, weights):
    return float(weights @ np.mean(errors**2, axis=1))


def center_by_group(values, pool, clock):
    centered = values.copy()
    for p, t in set(zip(pool, clock)):
        ids = (pool == p) & (clock == t)
        centered[ids] -= values[ids].mean(axis=0)
    return centered


def fit_gain(innovation, propagation, residual, train, val, w, wv):
    def design(x, op):
        return np.einsum("ni,njo->noij", x, op).reshape(len(x), op.shape[-1], -1)

    x = design(innovation[train], propagation[train])
    n, out, parameters = x.shape
    design_matrix = x.reshape(n * out, parameters)
    coef_path = []
    full_design = design(innovation, propagation)
    for lam in PENALTIES:
        target = residual[train].reshape(-1, 1)
        coef = ridge(design_matrix, target, np.repeat(w / out, out), lam).ravel()
        change = full_design @ coef
        mse = weighted_mse(change[val] - residual[val], wv)
        coef_path.append((mse, lam, coef.reshape(innovation.shape[1], -1)))
    return min(coef_path, key=lambda row: row[0])


def projected_risk(residual, operators, w):
    orthogonal = []
    for error, op in zip(residual, operators):
        coef = np.linalg.lstsq(op.T, error, rcond=1e-10)[0]
        orthogonal.append(error - coef @ op)
    baseline = weighted_mse(residual, w)
    return 1 - weighted_mse(np.array(orthogonal), w) / baseline


def fit_study(name, half, meta, x, y, static, n_input, pair_ids):
    study, pool, donor, split, source, target, traj, time, hours = meta.values()
    i, j, k = (ids[study[pair_ids[0]] == name] for ids in pair_ids)
    first = k == j
    tr_edges = (study == name) & (split == "train")
    tr, va = (first & (split[i] == arm) for arm in ("train", "val"))
    w_edge = balance(pool[tr_edges], donor[tr_edges])
    w, wv = (balance(pool[i[mask]], donor[i[mask]]) for mask in (tr, va))
    scale = np.maximum(np.sqrt(w_edge @ np.mean(x[tr_edges, :, :n_input] ** 2, axis=1)), .05)
    basis = rank8(static / np.outer(scale, scale))
    source_x, target_x = (a[:, half, :n_input] / scale for a in (x, y))
    z, z_next = source_x @ basis, target_x @ basis
    z_other = (x[:, 1 - half, :n_input] / scale) @ basis
    obs, future = x[:, 1 - half, n_input:], y[:, 1 - half, n_input:]
    reference_hours = hours[j[tr]][0]
    assert np.all(hours[j] == reference_hours)
    dt = hours[tr_edges] / reference_hours
    rate = np.array([
        minimize_scalar(lambda r: w_edge @ ((u * np.exp(-r * dt) - v)**2),
                        bounds=(0, 6), method="bounded").x
        for u, v in zip(z[tr_edges].T, z_next[tr_edges].T)
    ])
    reader = ridge(np.r_[z[tr_edges], z_next[tr_edges]],
                   np.r_[obs[tr_edges], future[tr_edges]], np.tile(w_edge / 2, 2), .02)
    unique_first, first_row, cut_index = np.unique(i, return_index=True, return_inverse=True)
    prior_once = z[unique_first] * np.exp(-hours[unique_first, None] / reference_hours * rate)
    delta_once = z[j[first_row]] - prior_once
    forecast_cut, delta = prior_once[cut_index], delta_once[cut_index]
    h = time[k] + hours[k] - time[j]
    decay = np.exp(-h[:, None] / reference_hours * rate)
    op = decay[:, :, None] * reader
    fixed_op = np.broadcast_to(np.exp(-rate[:, None]) * reader, op.shape)
    baseline = (forecast_cut * decay) @ reader
    baseline_cut = forecast_cut @ reader
    actual = future[k]
    actual_cut = obs[j]
    residual = actual - baseline
    _, penalty, gain = fit_gain(delta, op, residual, tr, va, w, wv)

    def advance(addition, operators=op):
        return baseline + np.einsum("ni,nio->no", addition, operators)

    correction_once = delta_once @ gain
    corrected_once = prior_once + correction_once
    fitted = correction_once[cut_index]
    corrected = corrected_once[cut_index]
    forecasts = {
        "stage_mean": np.zeros_like(baseline),
        "open": baseline,
        "skip_first": (z[i] * decay) @ reader,
        "half_update": advance(.5 * delta),
        "cut_restart": advance(delta),
        "future_update": (corrected * decay) @ reader,
        "fixed_future_effect": advance(fitted, fixed_op),
    }
    stage_code = (time[j, None] == np.unique(time[j])).astype(float)
    models = {}
    for label, features in {
        "latent_history": z[i], "latent_cut": z[j],
        "latent_both": np.c_[z[i], z[j]],
        "raw_history": source_x[i], "raw_cut": source_x[j],
        "raw_both": np.c_[source_x[i], source_x[j]],
    }.items():
        score, family, lam, coef, pred = direct(np.c_[stage_code, features], actual, tr, va, pool[i], donor[i])[0]
        models[label] = dict(validation_mse=score, family=family, penalty=lam)
        forecasts[label] = pred
    for label, features in {"latent_delta_direct": delta, "raw_both_correction": np.c_[source_x[i], source_x[j]]}.items():
        score, family, lam, coef, pred = direct(np.c_[stage_code, features], residual, tr, va, pool[i], donor[i])[0]
        models[label] = dict(validation_mse=score, family=family, penalty=lam)
        forecasts[label] = baseline + pred

    mask = split[i] == "test"
    cuts = dict(open=baseline_cut, half_update=(forecast_cut + .5 * delta) @ reader,
                cut_restart=z[j] @ reader, future_update=corrected @ reader)
    summary = dict(short_hours=float(reference_hours), gain_penalty=penalty, direct_fit=models, horizons={})
    for horizon in np.unique(h[mask]):
        test = mask & (h == horizon)
        groups, units, clock = pool[i[test]], donor[i[test]], time[j[test]]
        weights = balance(groups, units)
        obs_end, obs_cut = actual[test], actual_cut[test]
        y_change = obs_end - obs_cut
        errors = {a: p[test] - obs_end for a, p in forecasts.items()}
        centered = {a: center_by_group(v, groups, clock) for a, v in errors.items()}
        update = forecasts["future_update"][test] - baseline[test]
        score_gain = float(weights @ np.mean(2*update*residual[test] - update**2, axis=1))
        delta_mse = weighted_mse(errors["open"], weights) - weighted_mse(errors["future_update"], weights)
        np.testing.assert_allclose(score_gain, delta_mse, atol=1e-13)
        swapped_rows, original, wrong = [], [], []
        for a in np.flatnonzero(test):
            peers = np.flatnonzero(test & (pool[i] == pool[i[a]]) & (time[j] == time[j[a]]) & (donor[i] != donor[i[a]]))
            if len(peers):
                swapped_rows.append(a)
                original.append(np.mean((forecasts["future_update"][a] - actual[a])**2))
                wrong.append(np.mean((baseline[a] + fitted[peers] @ op[a] - actual[a])**2))
        ids = np.array(swapped_rows, dtype=int)
        ws = balance(pool[i[ids]], donor[i[ids]])
        summary["horizons"][str(horizon)] = dict(
            n=int(test.sum()), pools=len(set(groups)), donors=len(set(units)),
            endpoint={a: weighted_mse(v, weights)**.5 for a, v in errors.items()},
            individual_endpoint={a: weighted_mse(v, weights)**.5 for a, v in centered.items()},
            self_cut_change={a: weighted_mse(forecasts[a][test] - v[test] - y_change, weights)**.5 for a, v in cuts.items()},
            cut_readout={a: weighted_mse(v[test] - obs_cut, weights)**.5 for a, v in cuts.items()},
            by_pool={str(g): {a: float(np.sqrt(np.mean(v[groups == g]**2))) for a, v in errors.items()} for g in np.unique(groups)},
            future_update_gain_mse=delta_mse,
            endpoint_oracle_fraction=projected_risk(residual[test], op[test], weights),
            own_and_swap=dict(n=len(ids), own=float(np.sqrt(ws @ original)), wrong=float(np.sqrt(ws @ wrong))),
        )
    artifact = dict(i=i, j=j, k=k, test=mask, hour=h, pool=pool[i], donor=donor[i], clock=time[j],
                    actual=actual, actual_cut=actual_cut, rates=rate, gain=gain, reader=reader,
                    basis=basis, decay=decay, cut_prior=forecast_cut, cut_innovation=delta,
                    saved_corrected_state=corrected_once, cut_index=cut_index,
                    **{"pred_"+a: v for a, v in forecasts.items()},
                    **{"cut_"+a: v for a, v in cuts.items()})
    return summary, artifact


def main():
    out = Path("runs") / "primary"
    out.mkdir(parents=True, exist_ok=True)
    meta, src, tgt, inputs, outputs, static = load(EDGES, ATLAS)
    (_, _), (ref_x, ref_y) = stage_residual(meta, src, tgt)
    (x, y), budget = panel(EDGES, meta, np.r_[inputs, outputs])
    x -= ref_x[:, None, :]
    y -= ref_y[:, None, :]
    pair_ids = windows(meta)
    i, j, k = pair_ids
    np.testing.assert_array_equal(y[i], x[j])
    np.testing.assert_array_equal(y[j[k != j]], x[k[k != j]])
    receipt = {"budget_min": min(budget.values()), "budget_max": max(budget.values()), "scores": {}}
    for name in np.unique(next(iter(meta.values()))):
        for half in (0, 1):
            key = f"{name}_{half}"
            scores, arrays = fit_study(name, half, meta, x, y, static, len(inputs), pair_ids)
            receipt["scores"][key] = scores
            np.savez_compressed(out / f"{key}.npz", **arrays)
    (out / "scores.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
