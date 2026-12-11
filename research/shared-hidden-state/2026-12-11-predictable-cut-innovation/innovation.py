"""Recover the forecastable part of a cut update in a fixed shared EKAR flow."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


LEADS = (8, 4, 3)
H = np.array([1, 3, 7])


def panel(path):
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in ("plate", "well", "arm", "source_row", "proteins")}
        data["day"] = f["date" if "date" in f else "plate"].astype(str)
        raw = f["y"][:, 34:189].astype(float).reshape(-1, 31, 5)
    data["well"] = np.char.add(np.char.add(data.pop("plate").astype(str), "/"), data["well"].astype(str))
    data["arm"] = (data["arm"] == "inhibit").astype(int)
    valid = np.isfinite(raw).all((1, 2))
    return {**{k: v[valid] for k, v in data.items()}, "frames": raw[valid], "blocks": raw[valid].mean(2)}


def subset(d, use):
    return {k: v[use] for k, v in d.items()}


def weights(d):
    w = np.empty(len(d["day"]))
    days = np.unique(d["day"])
    for day in days:
        for a in (0, 1):
            mask = (d["day"] == day) & (d["arm"] == a)
            wells = np.unique(d["well"][mask])
            for well in wells:
                rows = mask & (d["well"] == well)
                w[rows] = 1 / (len(days) * len(wells) * rows.sum() * 2)
    return w


def fit(x, target, w, reg=0.05):
    w = w / w.sum()
    mean, center = w @ x, w @ target
    sd = np.sqrt(w @ ((x - mean)**2))
    sd[sd < 1e-8] = 1
    x0 = (x - mean) / sd
    xw = x0.T * w
    coef = np.linalg.solve(xw @ x0 + reg * np.eye(x.shape[1]), xw @ (target - center))
    return mean, sd, coef, center


def read(x, model):
    mean, sd, coef, center = model
    return (x - mean) / sd @ coef + center


def advance(x, w, a, step):
    k, mu = w["plain_k"][a], w["plain_mu"][a]
    return mu + (x[:, None] - mu) * np.exp(-np.atleast_1d(step)[None, :, None] * k)


def cut_panel(d, w):
    b = d["blocks"]
    scale, E = w["scale"], w["plain_E"]
    z0 = ((b[:, :3] - w["center"]) / scale) @ E
    path = np.concatenate((np.repeat(z0[:, None], 3, axis=1), advance(z0, w, 0, np.arange(1, 21))), axis=1)
    estimate = b[:, 2:3] + scale * (path - z0[:, None]).sum(2)
    # Both measurements have the same mean frame time, within every block.
    a = d["frames"][:, 20:23, [0, 4]].mean(2)
    b_half = d["frames"][:, 20:23, [1, 3]].mean(2)
    common = estimate[:, 20:23]
    ua, ub = ((a - common) / scale) @ E, ((b_half - common) / scale) @ E
    return z0, path, estimate, ua, ub


def predictions(z, z0, first, w):
    after = np.stack([advance(z, w, a, np.arange(1, 9)) for a in (0, 1)], axis=1)
    conversion = w["scale"]
    delta = conversion * (after - z[:, None, None]).sum(-1)
    absolute = first[:, None, None] + conversion * (after - z0[:, None, None]).sum(-1)
    return delta, absolute, after


def direct(train_x, test_x, target, d, w):
    pieces, params = [], []
    for a in (0, 1):
        select = (d["arm"] == a) & np.isfinite(target).all(1)
        model = fit(train_x[select], target[select], w[select])
        params.append(model)
        pieces.append(read(test_x, model))
    return np.stack(pieces, axis=1), params


def protein_models(d, state, w):
    heads = []
    y = d["proteins"].astype(float)
    threshold = np.isfinite(y).all(1)
    mean = (w[threshold] @ y[threshold]) / w[threshold].sum()
    std = np.sqrt((w[threshold] @ ((y[threshold] - mean)**2)) / w[threshold].sum())
    std = np.maximum(std, 1e-8)
    target = (y - mean) / std
    for a in (0, 1):
        select = threshold & (d["arm"] == a)
        heads.append(fit(state[select, a, -1], target[select], w[select]))
    return heads, mean, std, target


def groups(d, label):
    well = np.unique(d["well"])
    panel = []
    for a in (0, 1):
        grouped = {}
        for g in np.unique(label):
            users = []
            for k in well:
                ix = np.flatnonzero((d["well"] == k) & (d["arm"] == a) & (label == g))
                if len(ix) >= 12:
                    users.append(ix)
            if users:
                grouped[int(g)] = users
        panel.append(grouped)
    return panel


def supports(g):
    return sorted(g[0].keys() & g[1].keys())


def action_contrast(factual, alternate, grouped):
    cols = supports(grouped)
    avg = lambda v, pool: np.mean([v[ix].mean(0) for ix in pool], axis=0)
    truth, pred = [], []
    for g in cols:
        left, right = grouped[0][g], grouped[1][g]
        truth.append(avg(factual, right) - avg(factual, left))
        effect = alternate[:, 1] - alternate[:, 0]
        pred.append((avg(effect, left) + avg(effect, right)) / 2)
    return np.stack(truth), np.stack(pred)


def core_metrics(true_target, model_target, arm, w, grouped):
    own = model_target[np.arange(len(arm)), arm]
    e = ((own - true_target)**2)
    factual = np.sqrt(w @ e) if np.isfinite(e).all() else np.sqrt(np.nansum(w[:, None] * e, 0) /
                                                                    (w @ np.isfinite(e)))
    truth, estimate = action_contrast(true_target, model_target, grouped)
    delta = truth - estimate
    result = {"factual": factual.tolist(), "branch": np.sqrt(np.mean(delta**2, axis=0)).tolist()}
    if len(truth) > 1:
        result["interaction"] = np.sqrt(np.mean((delta - delta.mean(0))**2, axis=0)).tolist()
    return result


def swap_index(d, labels):
    idx = np.arange(len(labels))
    for well in np.unique(d["well"]):
        for g in np.unique(labels):
            p = np.flatnonzero((d["well"] == well) & (labels == g))
            idx[p] = np.roll(p, 1)
    return idx


def features(b, last, long):
    return b[:, :last+1] if long else np.c_[b[:, :3], b[:, last-2:last+1]]


def store(saved, name, *model):
    for a, params in enumerate(model):
        for key, value in zip(("mean", "sd", "coef", "bias"), params):
            saved[f"{name}_{a}_{key}"] = value


def fold(train, held, w, out, hold, dose):
    z0, start, _, a, b = cut_panel(train, w)
    q0, p, pre, ca, cb = cut_panel(held, w)
    ps, m = p[:, -1], start[:, -1]
    target, target_test = (a + b) / 2, (ca + cb) / 2
    wtr, wte = weights(train), weights(held)
    raw, tst = train["blocks"], held["blocks"]
    truth, obs = tst[:, 23:], tst[:, 22]
    y_level = raw[:, 23:]
    y_change = y_level - raw[:, 22:23]
    _, _, known = predictions(m + target, z0, raw[:, 2], w)
    head, mean_prot, std_prot, y_protein = protein_models(train, known, wtr)
    protein = (held["proteins"].astype(float) - mean_prot) / std_prot
    measured_rows = np.isfinite(protein).all(1)
    saved = dict(start=q0, base=ps, observed_a=ca, observed_b=cb, arm=held["arm"], well=held["well"],
                 day=held["day"], source_row=held["source_row"], raw=tst, truth=truth, protein=protein,
                 weights=wte, E=w["plain_E"], mu=w["plain_mu"], k=w["plain_k"], scale=w["scale"])
    store(saved, "protein", *head)
    high, trend = w["cutoffs"]
    label = 2 * (tst[:, 2] > high) + ((tst[:, 2] - tst[:, 1]) > trend).astype(int)
    peer = swap_index(held, label)
    cross_peer = np.arange(len(label))
    for well in np.unique(held["well"]):
        ii = np.flatnonzero(held["well"] == well)
        ordered = ii[np.argsort(label[ii], kind="stable")]
        cross_peer[ordered] = np.roll(ordered, len(ordered) // 2)
    swap_count = int(np.count_nonzero(peer != np.arange(len(peer))))
    grouped = groups(held, label)
    saved.update(group=label, swap=peer, cross_swap=cross_peer)
    # Placebo uses the same true future well labels, while both groups are still on EGF.
    empty = np.zeros((len(tst), 2, 2))
    pre_arm, _ = action_contrast(tst[:, [16, 18]] - tst[:, [14]], empty, grouped)
    post_arm, _ = action_contrast(truth[:, H] - obs[:, None], np.zeros((len(tst), 2, 3)), grouped)
    uniform = lambda a: np.sqrt(np.mean((a - a.mean(0))**2, axis=0)).tolist()
    branch_map = w["scale"] * (np.exp(-(H+1)[:, None] * w["plain_k"][1]) -
                              np.exp(-(H+1)[:, None] * w["plain_k"][0]))
    _, branch_singular, branch_axes = np.linalg.svd(branch_map, full_matrices=False)
    branch_axis = branch_axes[0]
    z_map = w["plain_E"] * np.exp(-20 * w["plain_k"][0])
    anchor_map = np.eye(3)[-1] - w["plain_E"].sum(1)
    cache_singular = np.linalg.svd(np.c_[z_map, anchor_map], compute_uv=False)
    res = dict(cells=len(label), swappable=swap_count, protein_cells=int(measured_rows.sum()),
               strata=supports(grouped), pre_placebo_interaction=uniform(pre_arm),
               post_observed_interaction=uniform(post_arm),
               branch_sensitivity=np.linalg.norm(branch_map, axis=1).tolist(),
               branch_singular=branch_singular.tolist(), cache_anchor_singular=cache_singular.tolist(),
               wells_by_stratum=[{str(g): len(rows) for g, rows in arm.items()} for arm in grouped], lead={})

    state_cal = fit(m, target, wtr)
    origin_cal = fit(raw[:, :3], target, wtr)
    full_cache_tr = np.c_[m, raw[:, 2] / w["scale"] - z0.sum(1)]
    full_cache_te = np.c_[ps, tst[:, 2] / w["scale"] - q0.sum(1)]
    anchor_cal = fit(full_cache_tr, target, wtr)
    store(saved, "state_calibration", state_cal)
    store(saved, "origin_calibration", origin_cal)
    store(saved, "anchor_calibration", anchor_cal)
    saved["branch_axis"] = branch_axis

    def evaluate(name, z, delta=None, level=None, prot=None):
        if z is not None:
            delta, level, future = predictions(z, q0, tst[:, 2], w)
            prot = np.stack([read(future[:, a, -1], head[a]) for a in (0, 1)], axis=1)
            saved[name + "_state"] = z
        saved.update({name + "_delta": delta, name + "_level": level, name + "_protein": prot})
        measured = np.average((prot[np.arange(len(prot)), held["arm"]][measured_rows] -
                               protein[measured_rows])**2, axis=0, weights=wte[measured_rows])
        return dict(change=core_metrics(truth[:, H] - obs[:, None], delta[:, :, H], held["arm"], wte, grouped),
                    level=core_metrics(truth[:, H], level[:, :, H], held["arm"], wte, grouped),
                    protein_rmse=float(np.sqrt(measured.mean())))

    for lead in LEADS:
        last = 22 - lead
        label_lead = f"lead{lead}_"
        modes = {"open": ps, "observed": ps + target_test,
                 "observed_half_a": ps + ca, "observed_half_b": ps + cb}
        modes["cache_calibrated"] = ps + read(ps, state_cal)
        modes["origin_calibrated"] = ps + read(tst[:, :3], origin_cal)
        modes["anchor_calibrated"] = ps + read(full_cache_te, anchor_cal)
        last_update = ((tst[:, last-2:last+1] - pre[:, last-2:last+1]) / w["scale"]) @ w["plain_E"]
        modes["early_update"] = advance(p[:, last] + last_update, w, 0, lead)[:, 0]
        receipt = {}
        for name, long in (("short", False), ("dense", True)):
            x, test_x = features(raw, last, long), features(tst, last, long)
            learned = fit(x, target, wtr)
            p_hat = read(test_x, learned)
            modes[name] = ps + p_hat
            store(saved, label_lead + name, learned)
            if long:
                modes["swap_dense"] = ps + p_hat[peer]
                modes["swap_dense_cross"] = ps + p_hat[cross_peer]
                actual_new = target_test - p_hat
                modes["swap_residual"] = ps + p_hat + actual_new[peer]
                modes["swap_residual_cross"] = ps + p_hat + actual_new[cross_peer]
                axis_part = (p_hat @ branch_axis)[:, None] * branch_axis
                modes["dense_branch_axis"] = ps + axis_part
                modes["dense_branch_normal"] = ps + p_hat - axis_part
                actual_axis = (actual_new @ branch_axis)[:, None] * branch_axis
                modes["observed_residual_axis"] = ps + p_hat + actual_axis
                modes["observed_residual_normal"] = ps + target_test - actual_axis
            err_a, err_b = ca - p_hat, cb - p_hat
            receipt[name + "_paired_cut_error"] = float(wte @ np.mean(err_a * err_b, axis=1))
            receipt[name + "_cut_error"] = float(np.sqrt(wte @ np.mean((target_test - p_hat)**2, axis=1)))
            for k, train_y in (("direct_change", y_change), ("direct_level", y_level), ("direct_protein", y_protein)):
                value, params = direct(x, test_x, train_y, train, wtr)
                store(saved, label_lead + k + "_" + name, *params)
                receipt.setdefault("direct_" + name, {})[k] = value
        # Appends the exact disjoint-frame cut observation the state update sees.
        cut_train = train["frames"][:, 20:23, [0, 1, 3, 4]].mean(2)
        cut_test = held["frames"][:, 20:23, [0, 1, 3, 4]].mean(2)
        xt, xv = np.c_[raw[:, :last+1], cut_train], np.c_[tst[:, :last+1], cut_test]
        added = {}
        for k, train_y in (("direct_change", y_change), ("direct_level", y_level), ("direct_protein", y_protein)):
            value, params = direct(xt, xv, train_y, train, wtr)
            added[k] = value
            store(saved, label_lead + "added_" + k, *params)
        direct_scores = {k: evaluate(label_lead + k, None, value["direct_change"], value["direct_level"],
                                    value["direct_protein"]) for k, value in
                         (("direct_short", receipt.pop("direct_short")), ("direct_dense", receipt.pop("direct_dense")),
                          ("direct_updated", added))}
        res["lead"][str(lead)] = dict(receipt, **direct_scores, **{
            key: evaluate(label_lead + key, z) for key, z in modes.items()})
    res["open_paired_cut_error"] = float(wte @ np.mean(ca * cb, axis=1))
    res["open_cut_error"] = float(np.sqrt(wte @ np.mean(target_test**2, axis=1)))
    np.savez_compressed(out / f"dose{dose}_held{hold}.npz", **saved)
    return res


def run(panel_path, frozen, out):
    out.mkdir(parents=True, exist_ok=True)
    source = panel(panel_path / "dose10.npz")
    target = panel(panel_path / "dose1.npz")
    stats = {"input": {}, "results": {}}
    for d in ("dose10.npz", "dose1.npz"):
        stats["input"][d] = sha256((panel_path / d).read_bytes()).hexdigest()
    for hold in np.unique(source["day"]):
        params = frozen / f"held_{hold}" / "weights.npz"
        stats["input"][f"held_{hold}"] = sha256(params.read_bytes()).hexdigest()
        with np.load(params, allow_pickle=False) as f:
            w = dict(f)
        train = subset(source, source["day"] != hold)
        assert set(w["training_dates"]) == set(train["day"]) and hold not in w["training_dates"]
        np.testing.assert_array_equal(train["source_row"], w["training_source_rows"])
        for dose, test in ((10, source), (1, target)):
            stats["results"][f"dose{dose}_held{hold}"] = fold(
                train, subset(test, test["day"] == hold), w, out, hold, dose)
    (out / "scores.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))
