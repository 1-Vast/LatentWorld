"""Test an early-rooted EKAR order on real, held-day treatment-by-stratum contrasts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from teacher import fit_reference


CLOCK = (48, 68, 88, 108, 128, 148)
HORIZONS = (10, 20, 40)
MODELS = ("root", "neutral", "direct", "direct_neutral", "direct_neutral_root")
SHUFFLES = 16


def read_panel(path):
    with np.load(path, allow_pickle=False) as f:
        d = {key: f[key] for key in ("y", "plate", "well", "arm", "source_row", "proteins")}
        names = f["protein_names"].tolist()
    assert d["y"].shape[1] == 190 and len(np.unique(d["source_row"])) == len(d["y"])
    d["day"] = d.pop("plate").astype(int)
    assert set(d["arm"]) == {"inhibit", "continue"}
    d["arm"] = (d["arm"] == "inhibit").astype(int)
    d["well"] = d["well"].astype(int)
    for day, well in np.unique(np.stack((d["day"], d["well"]), axis=1), axis=0):
        assert len(np.unique(d["arm"][(d["day"] == day) & (d["well"] == well)])) == 1
    return d, names


def take(d, mask):
    return {name: value[mask] for name, value in d.items()}


def well_weights(d):
    w = np.zeros(len(d["day"]))
    days = np.unique(d["day"])
    for day in days:
        wells = np.unique(d["well"][d["day"] == day])
        for well in wells:
            m = (d["day"] == day) & (d["well"] == well)
            w[m] = 1 / (len(days) * len(wells) * m.sum())
    return w


def history(d, end, offsets=(0, 1, 2, 3, 4)):
    blocks = d["y"][:, end - 14:end + 1].reshape(-1, 3, 5)
    return blocks[:, :, offsets].mean(axis=2)


def reference(train, end):
    points, times, identities = [], [], []
    for t in CLOCK:
        if t > end:
            break
        x = history(train, t)
        for day in np.unique(train["day"]):
            for well in np.unique(train["well"][train["day"] == day]):
                ids = np.flatnonzero((train["day"] == day) & (train["well"] == well) & np.isfinite(x).all(1))
                rng = np.random.default_rng([20261211, int(day), int(well), t])
                ids = rng.choice(ids, min(32, len(ids)), replace=False)
                points.extend(x[ids])
                times.extend([t] * len(ids))
                identities.extend(train["source_row"][ids])
    ref = fit_reference(np.asarray(points), np.asarray(times))
    ref["source_row"] = np.asarray(identities)
    ref["frame"] = np.asarray(times)
    return ref


def project(x, ref, tree):
    xy = ((x - ref["mean"]) / ref["scale"]) @ ref["axes"]
    dist, ids = tree.query(xy, k=12)
    weight = np.exp(-(dist / (dist[:, -1:] + 1e-12)) ** 2)
    weight /= weight.sum(1, keepdims=True)
    ranks = []
    for name in ("root_dist", "geometry_dist"):
        coord = ref[name]
        value = np.sum(weight * coord[ids], axis=1)
        ranks.append((np.searchsorted(np.sort(coord), value, side="right") + .5) / (len(coord) + 1))
    return np.column_stack(ranks), (dist[:, -1] > ref["train_neighborhood_q95"])


def observed_cut(d, end, ref, tree):
    x = history(d, end)
    keep = np.isfinite(x).all(1)
    cut = {k: d[k][keep] for k in ("day", "well", "arm", "source_row", "proteins")}
    cut["x"] = x[keep]
    cut["rank"], cut["outside_reference"] = project(cut["x"], ref, tree)
    cut["reporter"] = np.column_stack([
        d["y"][keep, end + dt - 4:end + dt + 1].mean(1) for dt in HORIZONS])
    return cut


def clock_check(d, end, ref, tree):
    stages = {}
    for t in CLOCK:
        if t > end:
            break
        x = history(d, t)
        keep = np.isfinite(x).all(1)
        w = well_weights(take({k: d[k] for k in ("day", "well")}, keep))
        rank, outside = project(x[keep], ref, tree)
        stages[str(t)] = {"mean_root": float(w @ rank[:, 0]), "mean_neutral": float(w @ rank[:, 1]),
                          "outside": float(w @ outside), "n": int(keep.sum())}
    a, b = history(d, end, (0, 2, 4)), history(d, end, (1, 3))
    keep = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    ra, rb = project(a[keep], ref, tree)[0], project(b[keep], ref, tree)[0]
    pairs = np.column_stack((d["day"][keep], d["well"][keep]))
    reliability = {}
    for day, well in np.unique(pairs, axis=0):
        m = (pairs[:, 0] == day) & (pairs[:, 1] == well)
        reliability[f"{day}_{well}"] = [float(spearmanr(ra[m, j], rb[m, j]).statistic) for j in (0, 1)]
    return {"stages": stages, "split_frame_spearman_by_well": reliability}


def median(x, w):
    order = np.argsort(x, kind="stable")
    return float(x[order[np.searchsorted(np.cumsum(w[order]), .5 * w.sum())]])


def features(x, rank, model):
    cols = []
    if model.startswith("direct"):
        cols.extend(x.T)
        cols.extend(x[:, i] * x[:, j] for i in range(3) for j in range(i, 3))
    if "neutral" in model:
        cols.extend((rank[:, 1], rank[:, 1] ** 2))
    if "root" in model:
        cols.extend((rank[:, 0], rank[:, 0] ** 2))
    return np.column_stack(cols)


def fit_ridge(x, y, w):
    mean, bias = w @ x, w @ y
    scale = np.sqrt(w @ (x - mean) ** 2)
    scale[scale < 1e-8] = 1
    v = (x - mean) / scale
    coef = np.linalg.solve(v.T @ (w[:, None] * v) + .1 * np.eye(x.shape[1]),
                           v.T @ (w[:, None] * (y - bias)))
    return mean, scale, coef, bias


def apply(x, pars):
    mean, scale, coef, bias = pars
    return (x - mean) / scale @ coef + bias


def cells_by_well(d, group):
    groups, counts = {}, []
    pairs = np.column_stack((d["day"], d["well"]))
    for day, well in np.unique(pairs, axis=0):
        mask = (d["day"] == day) & (d["well"] == well)
        arm = int(d["arm"][mask][0])
        lo, hi = np.flatnonzero(mask & ~group), np.flatnonzero(mask & group)
        included = min(len(lo), len(hi)) >= 8
        counts.append({"day": int(day), "well": int(well), "arm": arm, "low": len(lo), "high": len(hi),
                       "included": included})
        if included:
            groups.setdefault((int(day), arm), []).append((lo, hi))
    for day in np.unique(d["day"]):
        if any((day, arm) not in groups for arm in (0, 1)):
            raise ValueError(f"No evaluable two-stratum well in a factual arm of day {day}")
    return groups, counts


def factual_groups(y, groups):
    day_arm = {key: np.mean([[y[lo].mean(0), y[hi].mean(0)] for lo, hi in wells], axis=0)
               for key, wells in groups.items()}
    return np.stack([np.mean([v for (d, a), v in day_arm.items() if a == arm], axis=0) for arm in (0, 1)])


def score(y, pred, sets):
    obs = factual_groups(y, sets)
    truth = (obs[1, 1] - obs[1, 0]) - (obs[0, 1] - obs[0, 0])
    effects = factual_groups(pred[:, 1] - pred[:, 0], sets).mean(0)
    delta = effects[1] - effects[0]
    factual_mse = []
    for (_, arm), wells in sets.items():
        factual_mse.append(np.mean([np.mean((pred[ids, arm] - y[ids]) ** 2)
                                    for lo, hi in wells for ids in (np.r_[lo, hi],)]))
    return {"truth": truth.tolist(), "pred": delta.tolist(), "mse": float(np.mean((delta - truth) ** 2)),
            "factual_mse": float(np.mean(factual_mse))}


def fit_task(train, end, kind, boundary, xmean, xscale):
    keep = np.isfinite(train[kind]).all(1)
    d = take(train, keep)
    group = d["rank"][:, 0] > boundary
    sets, counts = cells_by_well(d, group)
    weight = well_weights(d)
    y = d[kind]
    scale = np.ones(y.shape[1])
    if kind == "proteins":
        scale = np.maximum(np.sqrt(weight @ (y - weight @ y) ** 2), 1e-8)
    y = y / scale
    means, fits = [], {}
    xs = (d["x"] - xmean) / xscale
    for a in (0, 1):
        m = d["arm"] == a
        w = well_weights(take(d, m))
        means.append(w @ y[m])
        for model in MODELS:
            fits[model, a] = fit_ridge(features(xs[m], d["rank"][m], model), y[m], w)
    return np.stack(means), factual_groups(y, sets), scale, fits, counts


def evaluate(train, held, end, kind, boundary, xmean, xscale, weights, out):
    keep = np.isfinite(held[kind]).all(1)
    d = take(held, keep)
    group = d["rank"][:, 0] > boundary
    sets, counts = cells_by_well(d, group)
    means, lookup, scale, fits, train_counts = weights
    y = d[kind] / scale
    x = (d["x"] - xmean) / xscale
    preds = {"zero": np.broadcast_to(means, (len(x), *means.shape)),
             "lookup": lookup[:, group.astype(int)].transpose(1, 0, 2)}
    for model in MODELS:
        f = features(x, d["rank"], model)
        preds[model] = np.stack([apply(f, fits[model, a]) for a in (0, 1)], axis=1)
    scores = {model: score(y, pred, sets) for model, pred in preds.items()}
    swapped = []
    orders = []
    for draw in range(SHUFFLES):
        order = np.arange(len(y))
        for w in np.unique(d["well"]):
            ids = np.flatnonzero(d["well"] == w)
            rng = np.random.default_rng([20261211, int(d["day"][0]), int(w), end, draw])
            shuffled = rng.permutation(ids)
            order[shuffled] = np.roll(shuffled, 1)
        rank = d["rank"].copy()
        rank[:, 0] = rank[order, 0]
        model = "direct_neutral_root"
        f = features(x, rank, model)
        pred = np.stack([apply(f, fits[model, a]) for a in (0, 1)], axis=1)
        swapped.append(score(y, pred, sets))
        orders.append(order)
    scores["swapped_root"] = {k: np.mean([s[k] for s in swapped], axis=0).tolist() for k in swapped[0]}
    arrays = {f"pred_{model}": pred for model, pred in preds.items()}
    arrays.update({f"{model}_{a}_{name}": v for (model, a), pars in fits.items()
                   for name, v in zip(("mean", "scale", "coef", "bias"), pars)})
    np.savez_compressed(out, **arrays, y=y, group=group, day=d["day"], well=d["well"], arm=d["arm"],
                        row=d["source_row"], x=x, ranks=d["rank"], shuffle_order=np.stack(orders), response_scale=scale,
                        cut_boundary=boundary, train_row=train["source_row"][np.isfinite(train[kind]).all(1)],
                        raw_center=xmean, raw_scale=xscale, group_lookup=lookup, arm_means=means)
    return {"eligible_cells": len(y), "train_support": train_counts, "held_support": counts, "models": scores}


def run(paneldir, out):
    out.mkdir(parents=True, exist_ok=True)
    inputs = {dose: paneldir / f"dose{dose}.npz" for dose in (10, 1)}
    panels = {dose: read_panel(path)[0] for dose, path in inputs.items()}
    result = {"source_sha256": {str(d): hashlib.sha256(p.read_bytes()).hexdigest() for d, p in inputs.items()},
              "protein_names": read_panel(inputs[10])[1], "folds": {}}
    for held_day in (1, 2, 3):
        high = panels[10]
        train_raw = take(high, high["day"] != held_day)
        for end in (148, 108):
            ref = reference(train_raw, end)
            tree = cKDTree(ref["train_projection"])
            train = observed_cut(train_raw, end, ref, tree)
            w = well_weights(train)
            mean = w @ train["x"]
            scale = np.maximum(np.sqrt(w @ (train["x"] - mean) ** 2), 1e-8)
            boundary = median(train["rank"][:, 0], w)
            folder = out / f"day{held_day}_frame{end}"
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder / "teacher.npz", **ref)
            kinds = ("reporter", "proteins") if end == 148 else ("reporter",)
            fits = {k: fit_task(train, end, k, boundary, mean, scale) for k in kinds}
            key = folder.name
            fold = {"threshold": boundary, "ref_rows": len(ref["frame"]), "neighbors": ref["graph_neighbors"],
                    "train_clock": clock_check(train_raw, end, ref, tree), "tests": {}}
            for dose in (10, 1):
                d = panels[dose]
                held_raw = take(d, d["day"] == held_day)
                assert not np.intersect1d(ref["source_row"], held_raw["source_row"]).size
                held = observed_cut(held_raw, end, ref, tree)
                test = {"clock": clock_check(held_raw, end, ref, tree)}
                for kind in kinds:
                    test[kind] = evaluate(train, held, end, kind, boundary, mean, scale, fits[kind],
                                          folder / f"dose{dose}_{kind}.npz")
                fold["tests"][str(dose)] = test
            result["folds"][key] = fold
    (out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paneldir", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.paneldir, args.out)
