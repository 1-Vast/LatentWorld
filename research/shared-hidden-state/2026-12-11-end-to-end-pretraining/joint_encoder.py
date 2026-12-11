"""Jointly optimize an atlas-initialized RNA encoder and a shared continuous-time flow."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh


DIM = 8
STEPS = 120
RIDGE = 0.01
SEED = 208
ARMS = ("frozen", "partial", "joint", "gradual", "random_joint",
        "static_temporal_only", "random_temporal_only")


def balance(pool, donor):
    weights = np.zeros(len(pool))
    pools = np.unique(pool)
    for p in pools:
        donors = np.unique(donor[pool == p])
        for d in donors:
            rows = (pool == p) & (donor == d)
            weights[rows] = 1 / (len(pools) * len(donors) * rows.sum())
    return weights


@dataclass
class Panel:
    study: np.ndarray
    pool: np.ndarray
    donor: np.ndarray
    split: np.ndarray
    time: np.ndarray
    hours: np.ndarray
    first: np.ndarray
    second: np.ndarray
    xs: np.ndarray
    xt: np.ndarray
    ys: np.ndarray
    yt: np.ndarray
    source_ref: np.ndarray
    target_ref: np.ndarray
    source_id: np.ndarray
    target_id: np.ndarray
    scale: np.ndarray
    cov: np.ndarray
    encoder_genes: np.ndarray
    score_genes: np.ndarray


def load_panel(edges, geometry):
    with np.load(geometry, allow_pickle=False) as f:
        enc, score, genes, cov = (f[k] for k in ("encoder_cols", "score_cols", "genes", "cov"))
    cols = np.r_[enc, score]
    assert len(enc) == 192 and len(score) == 128 and len(np.unique(cols)) == len(cols)
    with np.load(edges, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["feature_names"], genes)
        assert str(f["expression_unit"]) == "log1p_normalized" and not (f["event"].any() or f["active"].any())
        assert (f["source_observed"][:, cols] & f["target_observed"][:, cols]).all()
        study, pool, donor, split, time, hours, sid, tid, trajectory = (
            f[k] for k in ("background_id", "group_id", "source_canonical_donor_id", "split",
                           "source_time_hours", "elapsed_hours", "source_id", "target_id", "trajectory_id"))
        np.testing.assert_array_equal(donor, f["target_canonical_donor_id"])
        assert (hours > 0).all() and set(study) == {"Cuomo", "Jerber"}
        assert set(split) == {"train", "val", "test"}
        for role in np.unique(split):
            for ids in (pool, donor):
                assert not np.intersect1d(ids[split == role], ids[split != role]).size

        def population_mean(which):
            valid = f[which + "_valid"]
            counts = valid.sum(axis=1)
            assert (counts > 0).all()
            cells = f[which + "_x"][:, :, cols]
            return np.einsum("ncd,nc->nd", cells, valid, dtype=float) / counts[:, None]

        src, tgt = population_mean("source"), population_mean("target")

    pairs = []
    for tr in np.unique(trajectory):
        rows = np.flatnonzero(trajectory == tr)
        rows = rows[np.argsort(time[rows])]
        for i, j in zip(rows[:-1], rows[1:]):
            assert tid[i] == sid[j] and time[i] + hours[i] == time[j]
            assert (pool[i], donor[i], split[i]) == (pool[j], donor[j], split[j])
            np.testing.assert_array_equal(tgt[i], src[j])
            pairs.append((i, j))
    first, second = np.array(pairs).T
    both = np.r_[src, tgt]
    obs_id, obs_time = np.r_[sid, tid], np.r_[time, time + hours]
    bg, groups, units, fit = (np.tile(x, 2) for x in (study, pool, donor, split == "train"))
    reference = np.empty_like(both)
    for s in np.unique(bg):
        for t in np.unique(obs_time[bg == s]):
            match = (bg == s) & (obs_time == t)
            ids = np.flatnonzero(match & fit)
            _, unique = np.unique(obs_id[ids], return_index=True)
            ids = ids[unique]
            assert len(ids)
            reference[match] = balance(groups[ids], units[ids]) @ both[ids]
    residual_s, residual_t = np.split(both - reference, 2)
    source_ref, target_ref = np.split(reference[:, len(enc):], 2)
    train = split == "train"
    w = balance(pool[train], donor[train])
    scale = np.maximum(np.sqrt(w @ np.square(residual_s[train, :len(enc)])), 0.05)
    cov = cov / np.outer(scale, scale)
    cov = (cov + cov.T) / (2 * np.trace(cov))
    return Panel(study, pool, donor, split, time, hours, first, second,
                 residual_s[:, :len(enc)] / scale, residual_t[:, :len(enc)] / scale,
                 residual_s[:, len(enc):], residual_t[:, len(enc):], source_ref, target_ref,
                 sid, tid, scale, cov, genes[enc], genes[score])


def training_examples(p):
    train = p.split == "train"
    edge = np.flatnonzero(train)
    i, j = p.first[train[p.first]], p.second[train[p.first]]
    both_id = np.r_[p.source_id[edge], p.target_id[edge]]
    _, unique = np.unique(both_id, return_index=True)
    here_x = np.r_[p.xs[edge], p.xt[edge]][unique]
    here_y = np.r_[p.ys[edge], p.yt[edge]][unique]
    both_pool, both_donor = (np.tile(a[edge], 2)[unique] for a in (p.pool, p.donor))
    w = np.r_[0.2 * balance(both_pool, both_donor), 0.4 * balance(p.pool[edge], p.donor[edge]),
              0.4 * balance(p.pool[i], p.donor[i])]
    x, y = np.r_[here_x, p.xs[edge], p.xs[i]], np.r_[here_y, p.yt[edge], p.yt[j]]
    a = np.r_[np.zeros(len(unique)), p.hours[edge], p.hours[i]] / 24
    b = np.r_[np.zeros(len(unique) + len(edge)), p.hours[j]] / 24
    assert np.isclose(w.sum(), 1) and np.isfinite(x).all() and np.isfinite(y).all()
    return x, y, a, b, w


def attenuation(a, b, log_rate, kind):
    r = np.exp(log_rate)[None, :]
    d1, d2 = a[:, None] * r, b[:, None] * r
    if kind == "flow":
        g = np.exp(-d1) * np.exp(-d2)
        return g, -(d1 + d2) * g
    g = 1 / (1 + d1 + d2)
    return g, -(d1 + d2) * np.square(g)


def positive_qr(x):
    q, r = np.linalg.qr(x)
    return q * np.where(np.diag(r) < 0, -1, 1)


def tangent(q, direction, fixed):
    out = np.zeros_like(q)
    if fixed < DIM:
        anchor, free = q[:, :fixed], q[:, fixed:]
        grad = direction[:, fixed:] - anchor @ (anchor.T @ direction[:, fixed:])
        cross = free.T @ grad
        out[:, fixed:] = grad - free @ ((cross + cross.T) / 2)
    return out


def retract(q, delta, fixed):
    if fixed == DIM:
        return q.copy()
    anchor = q[:, :fixed]
    free = (q + delta)[:, fixed:]
    return np.column_stack((anchor, positive_qr(free - anchor @ (anchor.T @ free))))


def objective(q, log_rate, data, cov, replay, kind):
    x, y, a, b, w = data
    g, dg = attenuation(a, b, log_rate, kind)
    z = x @ q
    f = z * g
    weighted = f.T * w
    reader = np.linalg.solve(weighted @ f + RIDGE * np.eye(DIM), weighted @ y)
    err = f @ reader - y
    energy = w @ np.sum(np.square(y), axis=1)
    derivative = (2 / energy) * w[:, None] * (err @ reader.T)
    upstream = derivative * g
    future = a > 0
    g_future = x[future].T @ upstream[future]
    static = 1 - np.sum(q * (cov @ q))
    temporal = (w @ np.sum(np.square(err), axis=1) + RIDGE * np.sum(np.square(reader))) / energy
    return dict(loss=temporal + replay * static, static=static, temporal=temporal,
                reader=reader, q=x.T @ upstream - 2 * replay * (cov @ q),
                rate=np.sum(derivative * z * dg, axis=0), future_q=g_future)


def gradient_check(q, log_rate, data, cov, kind):
    rng = np.random.default_rng(73)
    dq = tangent(q, rng.normal(size=q.shape), 0)
    dq /= np.linalg.norm(dq)
    dr = rng.normal(size=DIM)
    dr /= np.linalg.norm(dr)
    result = objective(q, log_rate, data, cov, 1, kind)
    eps = 1e-5
    check = {}
    for name, d1, d2 in (("encoder", dq, np.zeros_like(dr)), ("generator", np.zeros_like(dq), dr)):
        plus = objective(retract(q, eps*d1, 0), log_rate + eps*d2, data, cov, 1, kind)["loss"]
        minus = objective(retract(q, -eps*d1, 0), log_rate - eps*d2, data, cov, 1, kind)["loss"]
        numeric = (plus - minus) / (2*eps)
        analytic = np.sum(result["q"] * d1) + result["rate"] @ d2
        np.testing.assert_allclose(numeric, analytic, atol=2e-7, rtol=2e-4)
        check[name] = dict(finite_difference=float(numeric), analytic=float(analytic))
    return check


def adam(gradient, first, second, step):
    first *= 0.9
    first += 0.1 * gradient
    second *= 0.999
    second += 0.001 * np.square(gradient)
    return (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)


def train_model(q0, data, cov, arm, kind, fixed_generator=False):
    q, log_rate = q0.copy(), np.full(DIM, np.log(0.04))
    qm, qv = np.zeros_like(q), np.zeros_like(q)
    rm, rv = np.zeros(DIM), np.zeros(DIM)
    replay = float("temporal_only" not in arm)
    history, free_steps = [], np.zeros(DIM, dtype=int)
    for step in range(1, STEPS + 1):
        fixed = {"frozen": DIM, "partial": DIM//2}.get(arm, 0)
        if arm == "gradual":
            fixed = DIM if step <= STEPS//3 else DIM//2 if step <= 2*STEPS//3 else 0
        result = objective(q, log_rate, data, cov, replay, kind)
        if step in (1, STEPS//3 + 1, 2*STEPS//3 + 1, STEPS):
            history.append(dict(step=step, fixed=fixed, objective=float(result["loss"]),
                                static=float(result["static"]), temporal=float(result["temporal"]),
                                future_tangent=float(np.linalg.norm(tangent(q, result["future_q"], 0))),
                                unlocked_future_tangent=float(np.linalg.norm(tangent(q, result["future_q"], fixed)))))
        free_steps[fixed:] += 1
        if fixed < DIM:
            grad = tangent(q, result["q"], fixed)[:, fixed:]
            update = np.zeros_like(q)
            update[:, fixed:] = adam(grad, qm[:, fixed:], qv[:, fixed:], free_steps[fixed:])
            q = retract(q, -0.0025 * tangent(q, update, fixed), fixed)
        if not fixed_generator:
            log_rate -= 0.025 * adam(result["rate"], rm, rv, step)
            log_rate = np.clip(log_rate, -10, 2)
    final = objective(q, log_rate, data, cov, replay, kind)
    np.testing.assert_allclose(q.T @ q, np.eye(DIM), atol=1e-10)
    if arm in ("frozen", "partial"):
        locked = DIM if arm == "frozen" else DIM//2
        np.testing.assert_array_equal(q[:, :locked], q0[:, :locked])
    overlap = np.linalg.svd(q0.T @ q, compute_uv=False)
    info = dict(history=history, objective=float(final["loss"]), static_risk=float(final["static"]),
                temporal_objective=float(final["temporal"]), replay_weight=replay, fixed_generator=fixed_generator,
                encoder_free_steps=free_steps.tolist(), encoder_delta=float(np.linalg.norm(q - q0)),
                subspace_projection_delta=float(np.sqrt(2) * np.linalg.norm(q - q0 @ (q0.T @ q))),
                largest_principal_angle_deg=float(np.rad2deg(np.arccos(np.clip(overlap.min(), -1, 1)))),
                rates_per_24h=np.exp(log_rate).tolist(),
                median_retention_984h=float(np.median(attenuation(np.array([41.]), np.zeros(1), log_rate, kind)[0])))
    return q, log_rate, final["reader"], info


def swap_index(p):
    i, j = p.first, p.second
    own, other, weights = [], [], []
    for row in range(len(i)):
        match = ((p.pool[i] == p.pool[i[row]]) & (p.split[i] == p.split[i[row]]) &
                 (p.time[i] == p.time[i[row]]) & (p.hours[i] == p.hours[i[row]]) &
                 (p.hours[j] == p.hours[j[row]]) & (p.donor[i] != p.donor[i[row]]))
        peers = np.flatnonzero(match)
        if peers.size:
            own.extend([row] * len(peers))
            other.extend(peers)
            weights.extend(balance(p.pool[i[peers]], p.donor[i[peers]]))
    return np.array(own, dtype=int), np.array(other, dtype=int), np.array(weights)


def assess(p, predict, swaps):
    i, j = p.first, p.second
    a, b = p.hours[i] / 24, p.hours[j] / 24
    zero = np.zeros_like(a)
    opened = predict(p.xs[i], a, b)
    mid = predict(p.xs[i], a, zero)
    restarted = predict(p.xs[j], zero, b)
    observed_cut = predict(p.xs[j], zero, zero)
    skipped = predict(p.xs[i], zero, b)
    updated = (opened + restarted) / 2
    truth, cut = p.yt[j], p.ys[j]
    change = truth - cut
    predictions = dict(open=opened, mid=mid, restart=restarted, read_cut=observed_cut, skip=skipped)
    errors = dict(open=opened - truth, mid=mid - cut, restart=restarted - truth, updated=updated - truth,
                  skip=skipped - truth, open_change=opened - mid - change,
                  restart_change=restarted - observed_cut - change,
                  updated_change=updated - (mid + observed_cut)/2 - change)
    losses = {k: np.mean(v*v, axis=1) for k, v in errors.items()}
    own, other, w = swaps
    eligible = np.bincount(own, minlength=len(i)) > 0
    for name, swapped, original in (
        ("open", opened[other], "open"), ("restart", restarted[other], "restart"),
        ("update", (opened[own] + restarted[other])/2, "updated"),
    ):
        wrong = np.mean(np.square(swapped - truth[own]), axis=1)
        losses["swap_" + name] = np.where(eligible, np.bincount(own, w * wrong, minlength=len(i)), np.nan)
        losses["own_" + name] = np.where(eligible, losses[original], np.nan)
    return predictions, losses


def summarize(p, losses):
    i = p.first
    result = {}
    for role in ("val", "test"):
        role_mask = p.split[i] == role
        groupings = {"all": role_mask}
        for labels in (p.study[i], p.pool[i]):
            groupings.update({str(g): role_mask & (labels == g) for g in np.unique(labels[role_mask])})
        result[role] = {}
        for group, rows in groupings.items():
            scores = {}
            for key, values in losses.items():
                use = rows & np.isfinite(values)
                if use.any():
                    scores[key] = float(np.sqrt(balance(p.pool[i[use]], p.donor[i[use]]) @ values[use]))
            result[role][group] = scores
    return result


def direct_kernel(x, h, ref, ref_h, kind, width):
    product = x @ ref.T / ref.shape[1]
    if kind == "rbf":
        distance = np.mean(x*x, axis=1)[:, None] + np.mean(ref*ref, axis=1) - 2 * product
        product = np.exp(-np.maximum(distance, 0) / (2 * width))
    return product * (0.5 + 0.5 * (h[:, None] == ref_h))


def fit_direct(x, h, y, w, vx, vh, vy, vw):
    dist = np.mean(x*x, axis=1)[:, None] + np.mean(x*x, axis=1) - 2 * (x @ x.T) / x.shape[1]
    positive = dist[dist > 1e-10]
    width = float(np.median(positive))
    assert width > 0
    sw = np.sqrt(w)
    best = None
    for kind in ("linear", "rbf"):
        k = direct_kernel(x, h, x, h, kind, width)
        v, u = eigh(sw[:, None] * k * sw, check_finite=False)
        projected = u.T @ (sw[:, None] * y)
        vk = direct_kernel(vx, vh, x, h, kind, width)
        for alpha in (0.0001, 0.001, 0.01, 0.1, 1.):
            dual = sw[:, None] * (u @ (projected / (np.maximum(v, 0) + alpha)[:, None]))
            score = float(np.sqrt(vw @ np.mean(np.square(vk @ dual - vy), axis=1)))
            if best is None or score < best[0]:
                best = score, kind, alpha, dual
    score, kind, alpha, dual = best

    def predict(query, days):
        return direct_kernel(query, days, x, h, kind, width) @ dual

    return predict, dict(kernel=kind, ridge=alpha, width=width, validation_endpoint=score), dual


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def run(args):
    p = load_panel(args.edges, args.geometry)
    data = training_examples(p)
    x, y, a, b, w = data
    i, j = p.first, p.second
    windows_train, windows_val = (p.split[i] == role for role in ("train", "val"))
    qs = eigh(p.cov)[1][:, -DIM:][:, ::-1]
    qr = positive_qr(np.random.default_rng(SEED).normal(size=qs.shape))
    swaps = swap_index(p)
    receipt = dict(geometry_sha256=sha256(args.geometry), edges_sha256=sha256(args.edges))
    receipt["registered_1093048_cells_23_donors"] = (
        receipt["geometry_sha256"] == "632685c610a17f3e45ace13eab24252cf478ac489756748e879cbeac967f72b8")
    receipt["registered_edges"] = (
        receipt["edges_sha256"] == "047cf2912515bc49f8e76ea194be01e33e16970ac4f50b82b4384fb231531443")
    receipt["training_examples"] = dict(now=int((a == 0).sum()), edges=int(((a > 0) & (b == 0)).sum()),
                                        windows=int((b > 0).sum()))
    counts = {}
    for role in np.unique(p.split):
        mask = p.split[i] == role
        counts[str(role)] = {str(g): dict(windows=int(u.sum()), donors=len(np.unique(p.donor[i[u]])),
                                         pools=len(np.unique(p.pool[i[u]]))) for g, u in
                             [("all", mask)] + [(s, mask & (p.study[i] == s)) for s in np.unique(p.study)]}
    weights = dict(init_static=qs, init_random=qr, scale=p.scale, static_cov=p.cov,
                   encoder_genes=p.encoder_genes, score_genes=p.score_genes)
    predictions = dict(first=i, second=j, split=p.split[i], pool=p.pool[i], study=p.study[i], donor=p.donor[i],
                       start_id=p.source_id[i], mid_id=p.source_id[j], end_id=p.target_id[j],
                       first_hours=p.hours[i], second_hours=p.hours[j], source_time_hours=p.time[i],
                       truth_residual=p.yt[j], cut_residual=p.ys[j], reference_end=p.target_ref[j],
                       reference_cut=p.source_ref[j], swap_own=swaps[0], swap_other=swaps[1], swap_weight=swaps[2])
    scores, fit_info = {}, {}

    def register(label, predict):
        forecast, losses = assess(p, predict, swaps)
        scores[label] = summarize(p, losses)
        predictions.update({label + "_" + k: v.astype(np.float32) for k, v in forecast.items()})
        predictions.update({label + "_mse_" + k: v for k, v in losses.items()})

    register("stage_mean", lambda x, a, b: np.zeros((len(x), y.shape[1])))
    checks = {kind: gradient_check(qs, np.full(DIM, np.log(0.04)), data, p.cov, kind)
              for kind in ("flow", "direct")}
    trials = [(kind, arm, False) for kind in ("flow", "direct") for arm in ARMS]
    trials += [("flow", arm, True) for arm in ("frozen", "joint", "gradual")]
    for kind, arm, fixed_generator in trials:
        label = ("fixed_" if fixed_generator else "") + kind + "_" + arm
        q0 = qr if arm.startswith("random") else qs
        q, rate, reader, info = train_model(q0, data, p.cov, arm, kind, fixed_generator)

        def predict(x, a, b):
            return ((x @ q) * attenuation(a, b, rate, kind)[0]) @ reader

        register(label, predict)
        d1, d2 = p.hours[i] / 24, p.hours[j] / 24
        zero = np.zeros_like(d1)
        one = attenuation(d1, zero, rate, kind)[0]
        two = attenuation(d2, zero, rate, kind)[0]
        merged = attenuation(d1 + d2, zero, rate, kind)[0]
        info["semigroup_max_abs"] = float(np.max(np.abs(one * two - merged)))
        if kind == "flow":
            assert info["semigroup_max_abs"] < 1e-12
        weights.update({label + "_encoder": q, label + "_log_rate": rate, label + "_reader": reader})
        if kind == "flow":
            predictions.update({label + "_source_state": p.xs[i] @ q,
                                label + "_predicted_cut_state": (p.xs[i] @ q) * one,
                                label + "_measured_cut_state": p.xs[j] @ q})
        fit_info[label] = info
        print(label, "train objective", info["objective"], flush=True)

    duration = (p.hours[i] + p.hours[j]) / 24
    val_w = balance(p.pool[i[windows_val]], p.donor[i[windows_val]])
    full, fit_info["full_direct"], dual = fit_direct(
        x, a+b, y, w, p.xs[i[windows_val]], duration[windows_val], p.yt[j[windows_val]], val_w)
    register("full_direct", lambda x, a, b: full(x, a+b))
    weights.update(full_direct_dual=dual, full_direct_train_x=x, full_direct_train_days=a+b)
    pair_x, pair_days = np.column_stack((p.xs[i], p.xs[j])), p.hours[j] / 24
    pair, fit_info["full_pair_direct"], dual = fit_direct(
        pair_x[windows_train], pair_days[windows_train], p.yt[j[windows_train]],
        balance(p.pool[i[windows_train]], p.donor[i[windows_train]]), pair_x[windows_val],
        pair_days[windows_val], p.yt[j[windows_val]], val_w)
    pair_pred = pair(pair_x, pair_days)
    losses = dict(updated=np.mean(np.square(pair_pred - p.yt[j]), axis=1))
    scores["full_pair_direct"] = summarize(p, losses)
    predictions.update(full_pair_direct_updated=pair_pred.astype(np.float32), full_pair_direct_mse_updated=losses["updated"])
    weights.update(full_pair_direct_dual=dual, full_pair_direct_train_x=pair_x[windows_train],
                   full_pair_direct_train_days=pair_days[windows_train])
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "weights.npz", **weights)
    np.savez_compressed(args.out / "predictions.npz", **predictions)
    summary = dict(inputs=receipt, counts=counts, steps=STEPS, dimension=DIM, gradient_checks=checks,
                   training=fit_info, scores=scores)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
