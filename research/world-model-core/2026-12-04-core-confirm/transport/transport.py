"""Forecast standardized RNA ranks from a measured 0 h population at 48 h."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ARCHIVE = Path("/root/autodl-tmp/lcw_reliability10_20261203/source")
PAIR = [(c, l) for c in (0., .5, .8, 1.) for l in (.25, 2., 16.)]
RIDGE = [(c, l) for c in (0., .5, .8, 1.) for l in (.05, .5, 5.)]
METHODS = ("pair_two", "pair_direct", "ridge", "kernel", "ridge_two",
           "ridge64", "kernel64", "common", "origin", "drift")


def normalized(v):
    return (v - v.mean(-1, keepdims=True)) / v.std(-1, keepdims=True).clip(1e-9)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def select(train, genes, panel):
    order = np.argsort([sha(g.encode()) for g in genes])
    eligible = train.mean((0, 1)) >= np.median(train.mean((0, 1)))
    by_hash = order[eligible[order]]
    ix = by_hash[:64] if panel == "hash" else by_hash[
        np.argsort(-train.mean(0).var(0)[by_hash], kind="stable")[:64]]
    bg = order[~np.isin(order, ix)][:256]
    return np.r_[ix, bg]


def order_state(v):
    d = v[..., :64, None] - v[..., None, 64:]
    return (d > 0).astype(float) + .5 * (d == 0)


def transition(u, v, q, c, l):
    # Each term counts one study. Half weights represent exactly tied ranks.
    prevalence = v.mean(0)
    lo = ((1 - u) * v).sum(0) + l * (1 - c) * prevalence
    hi = (u * v).sum(0) + l * ((1 - c) * prevalence + c)
    lo /= (1 - u).sum(0) + l
    hi /= u.sum(0) + l
    return lo + (hi - lo) * q


def reg(x, y, q, c, l, kernel=False):
    n = len(x)
    origin = x.mean(0)
    target = y.mean(0)
    # Carry only the observed target genes. Sentinel coordinates enter the
    # distance or cross-product whenever the full input is used.
    a, b = x - origin, q - origin
    residual = y - target - c * a[:, :y.shape[-1]]
    k = a @ a.T / a.shape[1]
    v = b @ a.T / a.shape[1]
    if kernel:
        dist = np.square(x[:, None] - x).mean(-1)
        nonzero = dist[dist > 0]
        denom = np.median(nonzero) if len(nonzero) else 1.
        k = np.exp(-dist / denom)
        v = np.exp(-np.square(q[:, None] - x).mean(-1) / denom)
        v = v - v.mean(1, keepdims=True) - k.mean(0) + k.mean()
        k = k - k.mean(1, keepdims=True) - k.mean(0) + k.mean()
    penalty = l * max(np.trace(k) / n, 1e-6)
    return target + c * b[:, :y.shape[-1]] + v @ np.linalg.solve(k + penalty * np.eye(n), residual)


def run(train, query, method, cfg, measured_mid=None):
    c, l = cfg
    if method.startswith("pair") or method in {"skip", "shuffled", "restart"}:
        u = order_state(train)
        q = order_state(query)
        a, m, b = u[:, 0], u[:, 1], u[:, 2]
        if method == "pair_direct":
            pred = transition(a, b, q, c, l)
        else:
            if method == "shuffled":
                m = np.roll(m, 1, axis=0)
            mid = transition(a, m, q, c, l)
            if method == "skip":
                mid = (q + (m - a).mean(0)).clip(0, 1)
            if method == "restart":
                mid = order_state(measured_mid)
            pred = transition(m, b, mid, c, l)
        return normalized(pred.mean(-1))
    x = normalized(train[..., :64])
    q = normalized(query[..., :64])
    if method == "origin":
        return q
    if method == "common":
        return np.repeat(x[:, 2].mean(0)[None], len(query), axis=0)
    if method == "drift":
        return q + (x[:, 2] - x[:, 0]).mean(0)
    # Scaling target and sentinel blocks separately preserves identical carry
    # units for the first 64 genes in the 64- and 320-feature regressions.
    if not method.endswith("64"):
        x = np.concatenate([x, normalized(train[..., 64:])], axis=-1)
        q = np.concatenate([q, normalized(query[..., 64:])], axis=-1)
    if method == "ridge_two":
        mid = reg(x[:, 0], x[:, 1], q, c, l)
        return reg(x[:, 1], x[:, 2, :64], mid, c, l)
    return reg(x[:, 0], x[:, 2, :64], q, c, l, method.startswith("kernel"))


def forecast(train, genes, origins, panel):
    ix = select(train, genes, panel)
    tr, qo = train[..., ix], origins[..., ix]
    methods, selected = {}, {}
    for model in METHODS:
        grid = PAIR if model.startswith("pair") else RIDGE
        if model in ("common", "drift", "origin"):
            grid = [(0, 0)]
        loss = []
        for cfg in grid:
            scores = []
            for j in range(len(tr)):
                use = np.arange(len(tr)) != j
                yp = run(tr[use], tr[j:j+1, 0], model, cfg)
                y = normalized(tr[j:j+1, 2, :64])
                scores.append(float(np.sqrt(np.mean((yp-y)**2))))
            loss.append(np.mean(scores))
        pick = int(np.argmin(loss))
        selected[model] = {"config": grid[pick], "inner_rmse": float(loss[pick])}
        methods[model] = run(tr, qo, model, grid[pick])
    for m in ("skip", "shuffled"):
        methods[m] = run(tr, qo, m, selected["pair_two"]["config"])
    return methods, selected, ix


def evaluate():
    dest = Path("archive-pred")
    dest.mkdir(exist_ok=True)
    result = {}
    for task in ("adipose", "muscle"):
        with np.load(ARCHIVE / (task + ".npz")) as data:
            x = data["x"].astype(float)
            genes, labels = data["genes"], data["ids"]
        for panel in ("dynamic", "hash"):
            out = []
            for j, study in enumerate(labels):
                use = np.arange(len(x)) != j
                p, cfg, ix = forecast(x[use], genes, x[j:j+1, 0], panel)
                tr = x[use][..., ix]
                p["restart"] = run(tr, x[j:j+1, 0][..., ix], "restart",
                                   cfg["pair_two"]["config"], x[j:j+1, 1][..., ix])
                target = normalized(x[j:j+1, 2][..., ix[:64]])
                np.savez_compressed(dest / f"{study}_{panel}.npz", **p, target=target, genes=genes[ix])
                loss = {m: float(np.sqrt(np.mean((v - target)**2))) for m, v in p.items()}
                out.append(dict(study=str(study), rmse=loss, selected=cfg))
            result[task+"_"+panel] = out
    save(Path("archive-summary.json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["archive"])
    args = parser.parse_args()
    evaluate()
