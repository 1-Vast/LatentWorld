"""Compare supervision for one stochastic daily population transition on frozen Cuomo splits."""

import argparse
from itertools import combinations, permutations, product
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2026-12-11-predictive-partition"))
from partition import CDF, error, fit_readout, scores, weights


ROLES = ("train", "val", "test")
N_STARTS = 40
SEED = 20261211
NEAR_MSE = 1e-8
MAP_TOL = 1e-4


def read_frozen(natural_run, partition_run):
    with np.load(natural_run / "predictions.npz", allow_pickle=False) as f:
        panel = {k: f[k] for k in ("observed", "counts", "group", "donor", "split", "population", "trajectory", "edges")}
    with np.load(partition_run / "predictions.npz", allow_pickle=False) as f:
        for key, value in panel.items():
            np.testing.assert_array_equal(f[key], value)
    role = panel["split"]
    train = role == "train"
    wt = weights(panel["group"][train], panel["donor"][train])
    with np.load(natural_run / "weights.npz", allow_pickle=False) as f:
        axis = {k: f[k] for k in ("axis", "cuts", "genes")}
        np.testing.assert_array_equal(f["train_rows"], np.flatnonzero(train))
        np.testing.assert_array_equal(f["val_rows"], np.flatnonzero(role == "val"))
        np.testing.assert_allclose(f["train_weight"], wt, atol=1e-14, rtol=0)
        kernel = f["shared24"][0]
    with np.load(partition_run / "weights.npz", allow_pickle=False) as f:
        for key, value in axis.items():
            np.testing.assert_array_equal(f[key], value)
        np.testing.assert_array_equal(f["train_rows"], np.flatnonzero(train))
        np.testing.assert_allclose(f["train_weight"], wt, atol=1e-14, rtol=0)
        a2 = f["encoders"][f["index_closed"].item()]
        np.testing.assert_array_equal(a2, f["encoders"][f["index_future"].item()])
        np.testing.assert_array_equal(a2, np.eye(2)[[0, 1, 1, 1]])
    a3 = np.eye(3)[[0, 1, 2, 2]]
    np.testing.assert_allclose(kernel, a3 @ kernel[[0, 1, 2]], atol=1e-9, rtol=0)
    np.testing.assert_equal(panel["observed"].shape, (68, 3, 4))
    np.testing.assert_equal([sum(role == s) for s in ROLES], [38, 12, 18])
    np.testing.assert_equal([len(np.unique(panel["group"][role == s])) for s in ROLES], [10, 3, 3])
    counts = panel["counts"]
    np.testing.assert_allclose(panel["observed"], counts / counts.sum(-1, keepdims=True), atol=1e-12, rtol=0)
    for sa, sb in combinations(ROLES, 2):
        for name in ("group", "donor", "population", "trajectory", "edges"):
            if np.intersect1d(panel[name][role == sa], panel[name][role == sb]).size:
                raise ValueError(f"Shared {name} across {sa} and {sb}")
    return panel, axis, {2: a2, 3: a3, 4: np.eye(4)}, wt


def cdf_loss_gradient(pred, target, w):
    delta = (pred - target) @ CDF
    return float(w @ np.mean(delta ** 2, axis=1)), (2 / 3) * (w[:, None] * delta) @ CDF.T


def tied_objective(flat, a, z0, end, w, adjacent=None):
    r = flat.reshape(a.shape[1], 4)
    mid_pred = z0 @ r
    mid_state = mid_pred @ a
    cost, derivative = cdf_loss_gradient(mid_state @ r, end, w)
    grad = mid_state.T @ derivative + z0.T @ (derivative @ r.T @ a.T)
    if adjacent is not None:
        z1, mid = adjacent
        first, df = cdf_loss_gradient(mid_pred, mid, w)
        second, ds = cdf_loss_gradient(z1 @ r, end, w)
        cost = .5 * first + .25 * second + .25 * cost
        grad = .5 * z0.T @ df + .25 * z1.T @ ds + .25 * grad
    return cost, grad.ravel()


def starting_readers(a):
    d = a.shape[1]
    lift = a.T / a.sum(0)[:, None]
    starts = [np.full((d, 4), .25)]
    for order in permutations(range(d)):
        starts.append(.98 * lift[list(order)] + .02 / 4)
    rng = np.random.default_rng(SEED + d)
    while len(starts) < N_STARTS:
        concentration = (.25, 1., 4.)[len(starts) % 3]
        starts.append(rng.dirichlet(np.full(4, concentration), size=d))
    return starts


def fit_tied(a, z0, end, w, starts, adjacent=None):
    d = a.shape[1]
    sums = np.repeat(np.eye(d), 4, axis=1)
    constraint = dict(type="eq", fun=lambda v: sums @ v - 1, jac=lambda v: sums)
    args = (a, z0, end, w, adjacent)
    readers = np.full((len(starts), d, 4), np.nan)
    losses = np.full(len(starts), np.nan)
    status = []
    for i, start in enumerate(starts):
        opt = minimize(tied_objective, start.ravel(), args=args, jac=True, method="SLSQP",
                       bounds=[(0., 1.)] * (4 * d), constraints=[constraint],
                       options=dict(ftol=1e-13, maxiter=1000))
        status.append(dict(start=i, solver_status=int(opt.status), iterations=int(opt.nit), message=str(opt.message)))
        r = opt.x.reshape(d, 4)
        if not opt.success or not np.isfinite(r).all() or r.min() < -1e-8 or np.max(abs(r.sum(1) - 1)) > 1e-8:
            continue
        r = np.maximum(r, 0.)
        readers[i] = r / r.sum(1, keepdims=True)
        losses[i] = tied_objective(readers[i].ravel(), *args)[0]
    valid = np.flatnonzero(np.isfinite(losses))
    if not len(valid):
        raise RuntimeError(f"No feasible converged fit for d={d}, joint={adjacent is not None}: {status}")
    chosen = valid[losses[valid] <= losses[valid].min() + 1e-12][0]
    return dict(selected=int(chosen), readers=readers, losses=losses, status=status)


def update_inputs(z0, z1, gain):
    weighted_source, weighted_mid = (1 - gain) * z0, gain * z1
    return weighted_source + weighted_mid, np.hstack((weighted_source, weighted_mid))


def fit_dimension(a, train_p, w, gain):
    src, mid, end = train_p.transpose(1, 0, 2)
    z0, z1 = src @ a, mid @ a
    teacher = fit_readout(np.vstack((z0, z1)), np.vstack((mid, end)), np.tile(w / 2, 2))
    starts = starting_readers(a)
    fits = dict(joint=fit_tied(a, z0, end, w, starts, adjacent=(z1, mid)),
                endpoint=fit_tied(a, z0, end, w, starts))
    readers = {"teacher": teacher, **{k: f["readers"][f["selected"]] for k, f in fits.items()}}
    pooled, stacked = update_inputs(z0, z1, gain)
    direct = {name: fit_readout(x, y, w) for name, x, y in (("direct_open", z0, end),
              ("direct_midpoint", z0, mid), ("direct_restart", z1, end),
              ("direct_update16", pooled, end), ("direct_update16_two_heads", stacked, end))}
    return readers, direct, fits


def forecast(r, a, z0, z1, gain):
    mid = z0 @ r
    predicted = mid @ a
    opened = predicted @ r
    updated = (1 - gain) * predicted + gain * z1
    np.testing.assert_allclose(opened @ a, z0 @ (r @ a) @ (r @ a), atol=1e-12, rtol=0)
    pred = dict(midpoint=mid, open=opened, restart=z1 @ r, update16=updated @ r, skip=mid, open_change=opened-mid)
    if np.array_equal(a, np.eye(4)):
        pred["update16_change"] = pred["update16"] - updated
    return pred


def paired(reference, model):
    by_pool = {g: x ** 2 - model["by_pool"][g] ** 2 for g, x in reference["by_pool"].items()}
    return dict(mse=reference["rmse"] ** 2 - model["rmse"] ** 2, by_pool=by_pool,
                pools_improved=sum(x > 1e-12 for x in by_pool.values()), pools=len(by_pool))


def peer_rows(group, donor):
    peers = []
    for g, d in zip(group, donor):
        other = np.flatnonzero((group == g) & (donor != d))
        peers.append((other, weights(group[other], donor[other]) if other.size else np.empty(0)))
    return peers


def wrong_donor(r, a, z0, gain, forecasts, end, peers):
    wrong = {key: np.full(len(z0), np.nan) for key in ("open", "restart", "update16")}
    predicted_part = (1 - gain) * (z0 @ r @ a @ r)
    for i, (idx, w) in enumerate(peers):
        if not idx.size:
            continue
        wrong["open"][i] = w @ error(forecasts["open"][idx], end[i])
        wrong["restart"][i] = w @ error(forecasts["restart"][idx], end[i])
        alternative = predicted_part[i] + gain[i] * forecasts["restart"][idx]
        wrong["update16"][i] = w @ error(alternative, end[i])
    return wrong


def swap_summary(own, wrong, group, donor):
    eligible = np.isfinite(wrong)
    g, d = group[eligible], donor[eligible]
    result = dict(rows=len(g), donors=len(np.unique(d)), pools=len(np.unique(g)))
    if len(g):
        def aggregate(rows):
            w = weights(g[rows], d[rows])
            matched = float(w @ own[eligible][rows])
            shuffled = float(w @ wrong[eligible][rows])
            return dict(own_rmse=np.sqrt(matched), wrong_rmse=np.sqrt(shuffled), wrong_minus_own_mse=shuffled-matched)
        result.update(aggregate(np.ones(len(g), bool)), by_pool={str(pool): aggregate(g == pool) for pool in np.unique(g)})
    return result


def signed_roots(r, a):
    # If L commutes with B=RA and L^2=I, (LR)A(LR)=BR. Probability constraints still apply.
    b = r @ a
    eigenvalues, vectors = np.linalg.eig(b)
    condition = np.linalg.cond(vectors)
    diagnostics = dict(eigenvalues=[[float(v.real), float(v.imag)] for v in eigenvalues],
                       eigenvector_condition=float(condition) if np.isfinite(condition) else None,
                       attempted=0, feasible_distinct=0)
    alternatives = {}
    if condition > 1e8 or not np.isfinite(condition):
        return alternatives, diagnostics
    inverse = np.linalg.inv(vectors)
    for signs in product((1, -1), repeat=len(r)):
        if all(s == 1 for s in signs):
            continue
        diagnostics["attempted"] += 1
        candidate = (vectors * np.asarray(signs)) @ inverse @ r
        if np.max(abs(candidate.imag)) > 1e-9:
            continue
        alt = candidate.real
        if alt.min() < -1e-9 or np.max(abs(alt.sum(1) - 1)) > 1e-9:
            continue
        alt = np.maximum(alt, 0.)
        alt /= alt.sum(1, keepdims=True)
        if np.max(abs(alt @ a @ alt - b @ r)) > 1e-8 or np.max(abs(alt - r)) < 1e-6:
            continue
        if any(np.max(abs(alt - other)) < 1e-6 for other in alternatives.values()):
            continue
        name = "sign_" + "".join("p" if s == 1 else "m" for s in signs)
        alternatives[name] = alt
    diagnostics["feasible_distinct"] = len(alternatives)
    return alternatives, diagnostics


def root_diagnostics(fit, a, p, group, donor, role):
    best = fit["readers"][fit["selected"]]
    near = np.flatnonzero(fit["losses"] <= np.nanmin(fit["losses"]) + NEAR_MSE)
    roots = {f"start_{i}": fit["readers"][i] for i in near}
    algebraic, spectrum = signed_roots(best, a)
    roots.update(algebraic)
    names, rs = list(roots), np.stack(list(roots.values()))
    maps = rs @ a @ rs
    pairs = []
    for i, j in combinations(range(len(rs)), 2):
        one = float(np.sqrt(error(rs[i], rs[j]).max()))
        two = float(np.max(abs(maps[i] - maps[j])))
        pairs.append((one, two, i, j))
    near_pairs = [pair for pair in pairs if pair[1] <= MAP_TOL]
    witness = None
    if near_pairs:
        one, two, i, j = max(near_pairs, key=lambda pair: pair[0])
        witness = dict(reader_ids=[names[i], names[j]], max_one_step_row_cdf_rms=one, max_two_step_fine_bin_gap=two, splits={})
    src, mid, end = p.transpose(1, 0, 2)
    ranges = {}
    for s in ROLES:
        keep = role == s
        w = weights(group[keep], donor[keep])
        z0, z1 = src[keep] @ a, mid[keep] @ a
        predictions = {"midpoint": z0 @ rs, "restart": z1 @ rs, "open": z0 @ maps}
        predictions["open_change"] = predictions["open"] - predictions["midpoint"]
        ranges[s] = {}
        for key, pred in predictions.items():
            target = mid[keep] if key == "midpoint" else end[keep]
            if key == "open_change":
                target = end[keep] - mid[keep]
            rmses = np.sqrt(error(pred, target) @ w)
            ranges[s][key] = [float(rmses.min()), float(rmses.max())]
            if witness is not None:
                witness["splits"].setdefault(s, {})[key] = dict(
                    prediction_disagreement=float(np.sqrt(w @ error(pred[i], pred[j]))),
                    observed_rmse=[float(rmses[i]), float(rmses[j])])
    lift = a.T / a.sum(0)[:, None]
    exchange = lift.copy()
    exchange[[0, 1]] = exchange[[1, 0]]
    report = dict(near_best_mse_tolerance=NEAR_MSE, near_best_starts=len(near), sign_search=spectrum,
                  root_ids=names, max_two_step_bin_gap_over_all_pairs=max((v[1] for v in pairs), default=0.),
                  max_one_step_row_cdf_rms_over_all_pairs=max((v[0] for v in pairs), default=0.),
                  nearly_equal_map_bin_tolerance=MAP_TOL, nearly_equal_pairs=len(near_pairs),
                  nearly_equal_pairs_with_one_step_row_cdf_rms_above_0_001=sum(v[0] > .001 for v in near_pairs),
                  largest_witness_among_nearly_equal_maps=witness, near_best_and_signed_rmse_range=ranges,
                  exact_model_family_example=dict(max_one_step_row_cdf_rms=float(np.sqrt(error(lift, exchange).max())),
                      max_two_step_fine_bin_gap=float(np.max(abs(lift @ a @ lift - exchange @ a @ exchange)))))
    return report, rs


def main(natural_run, partition_run, out):
    panel, axis, encoders, w = read_frozen(natural_run, partition_run)
    p, group, donor, role = (panel[k] for k in ("observed", "group", "donor", "split"))
    src, mid, end = p.transpose(1, 0, 2)
    count = panel["counts"][:, 1].sum(1, keepdims=True)
    gain = count / (16 + count)
    train = role == "train"
    fitted = {d: fit_dimension(a, p[train], w, gain[train]) for d, a in encoders.items()}
    peers = peer_rows(group, donor)
    artifacts = dict(**panel, gain16=gain)
    pars = dict(**axis, train_rows=np.flatnonzero(train), val_rows=np.flatnonzero(role == "val"), train_weight=w)
    report = dict(starts=N_STARTS, seed=SEED, input_sha256={f"{source}/{name}": hashlib.sha256((directory / name).read_bytes()).hexdigest()
                  for source, directory in (("natural", natural_run), ("partition", partition_run))
                  for name in ("predictions.npz", "weights.npz")}, dimensions={})
    for d, a in encoders.items():
        readers, direct, fits = fitted[d]
        z0, z1 = src @ a, mid @ a
        pooled, stacked = update_inputs(z0, z1, gain)
        ctrl = dict(direct_open=z0 @ direct["direct_open"], direct_midpoint=z0 @ direct["direct_midpoint"],
                    direct_restart=z1 @ direct["direct_restart"], direct_update16=pooled @ direct["direct_update16"],
                    direct_update16_two_heads=stacked @ direct["direct_update16_two_heads"],
                    mean_end=np.broadcast_to(w @ end[train], end.shape))
        ctrl["direct_open_change"] = ctrl["direct_open"] - ctrl["direct_midpoint"]
        ctrl["zero_change"] = np.zeros_like(end)
        if d == 4:
            updated_direct_mid = (1 - gain) * ctrl["direct_midpoint"] + gain * z1
            ctrl["direct_update16_change"] = ctrl["direct_update16"] - updated_direct_mid
        forecasts = {k: forecast(r, a, z0, z1, gain) for k, r in readers.items()}
        wrong = {k: wrong_donor(r, a, z0, gain, forecasts[k], end, peers) for k, r in readers.items()}
        prefix = f"d{d}_"
        pars[prefix + "A"] = a
        for name, r in {**readers, **direct}.items():
            pars[prefix + name] = r
        optimization = {}
        for name, f in fits.items():
            pars[prefix + name + "_all_readers"] = f["readers"]
            pars[prefix + name + "_all_losses"] = f["losses"]
            ok = np.isfinite(f["losses"])
            optimization[name] = dict(selected_start=f["selected"], converged=int(ok.sum()),
                                      training_loss=float(f["losses"][f["selected"]]),
                                      converged_loss_range=[float(f["losses"][ok].min()), float(f["losses"][ok].max())],
                                      solver_runs=f["status"])
        for label, preds in forecasts.items():
            for name, value in preds.items():
                artifacts[prefix + label + "_" + name] = value
            if d == 4:
                artifacts[prefix + label + "_updated_midpoint"] = (1 - gain) * preds["midpoint"] + gain * z1
            for name, value in wrong[label].items():
                artifacts[prefix + label + "_wrong_" + name + "_mse"] = value
        for name, pred in ctrl.items():
            artifacts[prefix + name] = pred
        for predictions in (ctrl, *forecasts.values()):
            for name, pred in predictions.items():
                change = name.endswith("_change")
                if not np.isfinite(pred).all() or pred.min() < -int(change) - 1e-9 or pred.max() > 1 + 1e-9:
                    raise ValueError(f"Invalid {name} forecast")
                np.testing.assert_allclose(pred.sum(1), 0. if change else 1., atol=1e-10, rtol=0)
        roots, root_readers = root_diagnostics(fits["endpoint"], a, p, group, donor, role)
        pars[prefix + "diagnostic_root_readers"] = root_readers
        pars[prefix + "diagnostic_root_ids"] = np.array(roots["root_ids"])
        singular = np.linalg.svd(np.sqrt(w[:, None]) * z0[train], compute_uv=False)
        block = dict(labels=a.argmax(1).tolist(), free_reader_parameters=3*d, optimization=optimization,
                     training_source_rank=int(np.linalg.matrix_rank(z0[train])), training_source_singular_values=singular.tolist(),
                     root_diagnostics=roots, splits={})
        for s in ROLES:
            keep = role == s
            g, donors = group[keep], donor[keep]
            def score(key, pred):
                target = mid if key in ("midpoint", "direct_midpoint") else end
                if key.endswith("_change"):
                    target = end - mid
                return scores(pred[keep], target[keep], g, donors)
            model_scores = {method: {k: score(k, pred) for k, pred in preds.items()} for method, preds in forecasts.items()}
            control_scores = {k: score(k, pred) for k, pred in ctrl.items()}
            comparisons, swaps = {}, {}
            for method, results in model_scores.items():
                comparisons[method] = {key + "_vs_teacher": paired(model_scores["teacher"][key], results[key])
                                       for key in results if key != "skip"}
                for key, baseline in (("midpoint", "direct_midpoint"), ("open", "direct_open"), ("open", "mean_end"),
                                      ("restart", "direct_restart"), ("update16", "direct_update16"),
                                      ("update16", "direct_update16_two_heads"), ("open_change", "direct_open_change"),
                                      ("open_change", "zero_change")):
                    comparisons[method][key + "_vs_" + baseline] = paired(control_scores[baseline], results[key])
                if d == 4:
                    for baseline in ("direct_update16_change", "zero_change"):
                        comparisons[method]["update16_change_vs_" + baseline] = paired(control_scores[baseline], results["update16_change"])
                comparisons[method]["open_vs_skip"] = paired(results["skip"], results["open"])
                comparisons[method]["update16_vs_open"] = paired(results["open"], results["update16"])
                swaps[method] = {k: swap_summary(error(forecasts[method][k][keep], end[keep]), v[keep], g, donors)
                                 for k, v in wrong[method].items()}
            block["splits"][s] = dict(rows=int(keep.sum()), donors=len(np.unique(donors)), pools=len(np.unique(g)),
                                     models=model_scores, controls=control_scores, comparisons=comparisons, swaps=swaps)
        report["dimensions"][str(d)] = block
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", **artifacts)
    np.savez_compressed(out / "weights.npz", **pars)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--natural-run", type=Path, required=True, help="Frozen natural_kernel.py output directory")
    parser.add_argument("--partition-run", type=Path, required=True, help="Frozen partition.py output directory")
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    main(opts.natural_run, opts.partition_run, opts.out)
