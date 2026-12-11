"""Learn two population states from the frozen Cuomo four-bin panel."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


CDF = np.triu(np.ones((4, 4)))[:, :3]


def weights(group, donor):
    w = np.zeros(len(group))
    for g in np.unique(group):
        here = group == g
        for d in np.unique(donor[here]):
            rows = here & (donor == d)
            w[rows] = 1 / (len(np.unique(group)) * len(np.unique(donor[here])) * rows.sum())
    return w


def error(pred, target):
    return np.mean(((pred - target) @ CDF) ** 2, axis=-1)


def fit_readout(x, y, w):
    """Least-squares CDF forecast with one four-bin simplex row per source state."""
    n = x.shape[1]
    def objective(values):
        delta = (x @ values.reshape(n, 4) - y) @ CDF
        grad = (2 / 3) * x.T @ (w[:, None] * delta) @ CDF.T
        return float(w @ np.mean(delta ** 2, axis=1)), grad.ravel()

    row_sum = np.repeat(np.eye(n), 4, axis=1)
    result = minimize(objective, np.full(n * 4, .25), jac=True, method="SLSQP",
                      bounds=[(0, 1)] * (n * 4), constraints=[dict(type="eq",
                      fun=lambda v: row_sum @ v - 1, jac=lambda v: row_sum)],
                      options=dict(ftol=1e-13, maxiter=1000))
    if not result.success:
        raise ValueError(f"Readout fit failed: {result.message}")
    r = np.clip(result.x.reshape(n, 4), 0, 1)
    return r / r.sum(axis=1, keepdims=True)


def candidates(train, w):
    p0, p1, p2 = train.transpose(1, 0, 2)
    starts = np.vstack((p0, p1))
    futures = np.vstack((p1, p2))
    adjacent_w = np.tile(w / 2, 2)
    snapshots = np.vstack((p0, p1, p2))
    snapshot_w = np.tile(w / 3, 3)
    fine = fit_readout(starts, futures, adjacent_w)
    records, models = [], []
    for bits in product((0, 1), repeat=3):
        if not any(bits):
            continue
        labels = np.array((0, *bits))
        a = np.eye(2)[labels]
        static = fit_readout(snapshots @ a, snapshots, snapshot_w)
        r = fit_readout(starts @ a, futures, adjacent_w)
        b = r @ a
        future_loss = float(adjacent_w @ error(starts @ a @ r, futures))
        gap = (fine @ a - a @ b)[:, 1]
        closure_loss = float(np.mean(gap ** 2))
        records.append(dict(labels=labels.tolist(),
                            static=float(snapshot_w @ error(snapshots @ a @ static, snapshots)),
                            future=future_loss, closure_penalty=closure_loss,
                            closed=future_loss + closure_loss, worst_coarse_gap=float(abs(gap).max()),
                            coarse_design_rank=int(np.linalg.matrix_rank(starts @ a))))
        models.append((a, r, b, static))
    chosen = {}
    for rule in ("static", "future", "closed"):
        best = min(entry[rule] for entry in records)
        chosen[rule] = next(i for i, entry in enumerate(records) if entry[rule] <= best + 1e-12)
    return fine, models, records, chosen


def scores(pred, y, group, donor):
    w = weights(group, donor)
    by_pool, centered = {}, []
    loss = error(pred, y)
    for g in np.unique(group):
        rows = group == g
        wg = w[rows] / w[rows].sum()
        by_pool[str(g)] = float(np.sqrt(wg @ loss[rows]))
        if len(np.unique(donor[rows])) >= 2:
            centered.append(wg @ error(pred[rows] - wg @ pred[rows], y[rows] - wg @ y[rows]))
    return dict(rmse=float(np.sqrt(w @ loss)), by_pool=by_pool,
                centered_rmse=float(np.sqrt(np.mean(centered))) if centered else None)


def swap_controls(p, group, donor, a, r, b, fine, train_mean):
    """Average losses over all other donors in the same pool, balancing their lines."""
    own_open, peer_open, own_fine, peer_fine, coarse = [], [], [], [], []
    ids = []
    by_pool = {}
    max_mass_error = 0.
    for i in range(len(p)):
        peers = np.flatnonzero((group == group[i]) & (donor != donor[i]))
        if not len(peers):
            continue
        ids.append(i)
        wp = weights(group[peers], donor[peers])
        pred = p[i, 0] @ a @ b @ r
        own_open.append(error(pred, p[i, 2]))
        peer_open.append(wp @ error(p[peers, 0] @ a @ b @ r, p[i, 2]))
        own_edge, peer_edge, coarse_edge = [], [], []
        for t in (0, 1):
            src = p[i, t]
            shifted = np.zeros((len(peers), 4))
            for block in (0, 1):
                keep = a[:, block].astype(bool)
                parts = p[peers, t][:, keep]
                mass = parts.sum(1, keepdims=True)
                fallback = train_mean[keep] / train_mean[keep].sum()
                conditional = np.divide(parts, mass, out=np.tile(fallback, (len(peers), 1)), where=mass > 0)
                shifted[:, keep] = src[keep].sum() * conditional
            max_mass_error = max(max_mass_error, float(abs(shifted @ a - src @ a).max()))
            own_edge.append(error(src @ fine, p[i, t + 1]))
            peer_edge.append(wp @ error(shifted @ fine, p[i, t + 1]))
            coarse_edge.append(error(src @ a @ r, p[i, t + 1]))
        own_fine.append(own_edge)
        peer_fine.append(peer_edge)
        coarse.append(coarse_edge)
    if not ids:
        return dict(eligible=0)
    if max_mass_error > 1e-10:
        raise ValueError("Within-block replacement changed the retained coordinates")
    eligible_g, eligible_d = group[ids], donor[ids]
    arrays = dict(own_open=own_open, wrong_source_open=peer_open, own_fine=own_fine,
                  wrong_within_block_fine=peer_fine, own_coarse=coarse)
    def average(mask):
        wm = weights(eligible_g[mask], eligible_d[mask])
        return {key: np.sqrt(wm @ np.asarray(values)[mask]).tolist() for key, values in arrays.items()}
    for g in np.unique(eligible_g):
        by_pool[str(g)] = average(eligible_g == g)
    return dict(eligible=len(ids), eligible_donors=len(np.unique(eligible_d)),
                max_retained_mass_error=max_mass_error, rmse=average(np.ones(len(ids), bool)), by_pool=by_pool)


def coupling_witness(p):
    """Two joints per adjacent pair with identical observed marginals."""
    x, y = p[:, :-1], p[:, 1:]
    joint = x[..., :, None] * y[..., None, :]
    c, d = x.cumsum(-1), y.cumsum(-1)
    left = np.maximum((c - x)[..., :, None], (d - y)[..., None, :])
    ordered = np.maximum(0, np.minimum(c[..., :, None], d[..., None, :]) - left)
    for matrix in (joint, ordered):
        np.testing.assert_allclose(matrix.sum(-1), x, atol=1e-12)
        np.testing.assert_allclose(matrix.sum(-2), y, atol=1e-12)
    return .5 * abs(joint - ordered).sum(axis=(-1, -2))


def main(natural_run, out):
    with np.load(natural_run / "predictions.npz", allow_pickle=False) as f:
        p, counts, group, donor, role = (f[k] for k in ("observed", "counts", "group", "donor", "split"))
        ids = {k: f[k] for k in ("population", "trajectory", "edges")}
        legacy = {k: f[k] for k in ("direct_open", "shared24")}
    with np.load(natural_run / "weights.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["train_rows"], np.flatnonzero(role == "train"))
        np.testing.assert_array_equal(f["val_rows"], np.flatnonzero(role == "val"))
        axis, cuts, genes = (f[k] for k in ("axis", "cuts", "genes"))
    roles = ("train", "val", "test")
    assert p.shape == (68, 3, 4) and [sum(role == s) for s in roles] == [38, 12, 18]
    assert [len(set(group[role == s])) for s in roles] == [10, 3, 3]
    np.testing.assert_allclose(p, counts / counts.sum(-1, keepdims=True), atol=1e-12)
    for sa, sb in combinations(roles, 2):
        for unit in (group, donor, ids["population"]):
            assert not set(unit[role == sa].ravel()) & set(unit[role == sb].ravel())
    train = role == "train"
    w = weights(group[train], donor[train])
    fine, models, records, chosen = candidates(p[train], w)
    a, r, b, _ = models[chosen["closed"]]
    direct = fit_readout(p[train, 0] @ a, p[train, 2], w)
    # All assignments and all new coefficients are determined before scoring validation or test.
    p0, p1, p2 = p.transpose(1, 0, 2)
    predictions = dict(archive_direct=legacy["direct_open"], archive_shared=legacy["shared24"],
                       direct_same_capacity=p0 @ a @ direct, fine_shared=p0 @ fine @ fine,
                       stage_mean=np.broadcast_to(w @ p2[train], p2.shape))
    adjacent = {}
    for rule, idx in chosen.items():
        encoder, reader, transition, _ = models[idx]
        predictions[rule] = p0 @ encoder @ transition @ reader
        adjacent[rule] = np.stack((p0 @ encoder @ reader, p1 @ encoder @ reader), axis=1)
        np.testing.assert_allclose(predictions[rule] @ encoder, p0 @ encoder @ transition @ transition,
                                   atol=1e-12)
    adjacent["fine_shared"] = np.stack((p0 @ fine, p1 @ fine), axis=1)
    adjacent["stage_mean"] = np.broadcast_to(np.einsum('n,ntj->tj', w, p[train, 1:]), p[:, 1:].shape)
    for forecast in [*predictions.values(), *adjacent.values()]:
        if not np.isfinite(forecast).all() or forecast.min() < -1e-9:
            raise ValueError("Invalid forecast probabilities")
        np.testing.assert_allclose(forecast.sum(-1), 1., atol=1e-9)
    witness = coupling_witness(p)
    train_mean = w @ p[train].mean(1)
    assert np.all(train_mean > 0)
    report = dict(selected={k: records[v]["labels"] for k, v in chosen.items()}, candidates=records,
                  fine_input_rank=int(np.linalg.matrix_rank(p[train, :2].reshape(-1, 4))), splits={})
    for split in roles:
        keep = role == split
        g, d = group[keep], donor[keep]
        results = {k: scores(y[keep], p2[keep], g, d) for k, y in predictions.items()}
        step = {k: [scores(y[keep, t], p[keep, t + 1], g, d) for t in (0, 1)] for k, y in adjacent.items()}
        vs = {}
        for ref in predictions:
            if ref != "closed":
                vs[ref] = {pool: v ** 2 - results["closed"]["by_pool"][pool] ** 2
                           for pool, v in results[ref]["by_pool"].items()}
        report["splits"][split] = dict(open48=results, adjacent24=step, reference_minus_closed_mse=vs,
                                      swaps=swap_controls(p[keep], g, d, a, r, b, fine, train_mean),
                                      coupling_tv_mean=(weights(g, d) @ witness[keep]).tolist(),
                                      coupling_tv_max=witness[keep].max(0).tolist())
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", observed=p, counts=counts, group=group, donor=donor, split=role,
                        **ids, **predictions, **{"adjacent_" + k: v for k, v in adjacent.items()},
                        coupling_tv=witness)
    np.savez_compressed(out / "weights.npz", axis=axis, cuts=cuts, genes=genes, train_rows=np.flatnonzero(train),
                        train_weight=w, fine=fine, direct=direct, train_mean=train_mean,
                        encoders=np.stack([v[0] for v in models]), readers=np.stack([v[1] for v in models]),
                        transitions=np.stack([v[2] for v in models]), static_readers=np.stack([v[3] for v in models]),
                        **{"index_" + k: v for k, v in chosen.items()})
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--natural-run", type=Path, required=True, help="Frozen natural_kernel.py output directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.natural_run, args.out)
