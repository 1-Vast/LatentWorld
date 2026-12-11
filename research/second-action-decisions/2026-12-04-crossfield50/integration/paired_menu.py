"""Train readouts only on observed midpoints and complete functional training menus."""
import argparse
import itertools
from pathlib import Path

import numpy as np


ARCHIVE = Path("/root/autodl-tmp/lcw_branch_native_functional_20261204a")
METHODS = ("common", "origin_direct", "direct", "graph", "swap", "skip",
           "uniform", "random_axes", "shuffle_weight", "same_map", "same_map_direct")
DIRECT = [(kernel, alpha) for kernel in ("linear", "rbf") for alpha in (.1, 1., 10.)]
GRAPH = [(rank, alpha) for rank in (1, 2, 4) for alpha in (.1, 1.)]


def load_panel(name, pdo_file):
    path = pdo_file if name == "PDO" else ARCHIVE / (name + "-input.npz")
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def metadata(data, train, query):
    stages = data["stage"]
    distinct, train_stage = np.unique(stages[train], return_inverse=True)
    query_stage = np.searchsorted(distinct, stages[query])
    assert np.array_equal(distinct[query_stage], stages[query])
    train_average = np.eye(len(distinct))[train_stage].T
    train_average /= train_average.sum(axis=1, keepdims=True)
    return train_stage, query_stage, train_average


def make_kernel(data, train, query, donor, kind, train_stage, query_stage, ref):
    x = data["start"]
    increment = data["mid"] - x
    train_blocks = [x[train]]
    query_blocks = [x[query]]
    if kind != "start":
        deltas = increment[donor] if kind != "skip" else (ref @ increment[train])[query_stage]
        train_blocks += [data["mid"][train], increment[train]]
        query_blocks += [x[query] + deltas, deltas]
    ktt = np.zeros((len(train), len(train)))
    kqt = np.zeros((len(query), len(train)))
    norms = np.zeros(len(query))
    for t, q in zip(train_blocks, query_blocks):
        means = ref @ t
        scale = np.maximum(t.std(0), .15)
        a = (t - means[train_stage]) / scale
        b = (q - means[query_stage]) / scale
        ktt += a @ a.T / a.shape[1]
        kqt += b @ a.T / a.shape[1]
        norms += np.mean(b*b, axis=1)
    return ktt, kqt, norms


def feature_axes(grams, radial):
    t, q, norms = grams
    if radial:
        d = np.maximum(t.diagonal()[:, None] + t.diagonal()[None, :] - 2*t, 0.)
        positives = d[d > 1.e-10]
        width = np.median(positives) if len(positives) else 1.
        dq = np.maximum(norms[:, None] + t.diagonal()[None, :] - 2*q, 0.)
        t, q = np.exp(-d/width), np.exp(-dq/width)
    scale = max(np.trace(t)/len(t), 1.e-12)
    vals, vectors = np.linalg.eigh(t / scale)
    good = np.flatnonzero(vals > 1.e-8 * max(1., vals[-1]))[::-1]
    return vals[good], vectors[:, good], q @ vectors[:, good] / scale


def restore(edges, weight, a, b, n):
    # Fix the additive constant by requiring a zero-sum menu.
    lap = np.zeros((n, n))
    lap[a, b] = lap[b, a] = -weight
    np.fill_diagonal(lap, -lap.sum(1))
    rhs = np.zeros((n, len(edges)))
    np.add.at(rhs, a, (edges*weight).T)
    np.add.at(rhs, b, -(edges*weight).T)
    return np.linalg.solve(lap + np.ones((n, n))/n, rhs).T


def fold(data, train, query, donor, kind="measured", controls=False):
    rep = data["rep"][train]
    y = np.nanmean(rep, axis=2)
    n = y.shape[1]
    ts, qs, ref = metadata(data, train, query)
    common = ref @ y
    y = y - common[ts]
    y -= y.mean(1, keepdims=True)
    a, b = np.triu_indices(n, 1)
    dy = y[:, a] - y[:, b]
    observed_var = np.mean(dy*dy, axis=0)
    var_mean = np.nanvar(rep, axis=2, ddof=1)/np.sum(np.isfinite(rep), axis=2)
    noise = var_mean.mean(0)
    reliability = np.clip(1-(noise[a]+noise[b])/np.maximum(observed_var, 1.e-12), .05, 1.)
    grams = make_kernel(data, train, query, donor, kind, ts, qs, ref)
    outputs = {}
    fit = {"train": train, "stage_ref": ref, "mean_utility": common, "weight": reliability}
    uniform = np.ones_like(reliability)
    rng = np.random.default_rng(412)
    for kernel in ("linear", "rbf"):
        vals, vec, projected = feature_axes(grams, kernel == "rbf")
        beta = vec.T @ y
        fit[kernel+"_eigenvalue"] = vals
        fit[kernel+"_basis"] = vec
        fit[kernel+"_beta"] = beta
        for k, alpha in DIRECT:
            if k == kernel:
                outputs[k, alpha] = common[qs] + (projected/(vals+alpha)) @ beta
        if kernel == "rbf" or kind == "start":
            continue
        beta_edge = beta[:, a] - beta[:, b]
        scores = np.abs(beta_edge)
        ranks = np.argsort(np.argsort(-scores, axis=0, kind="stable"), axis=0, kind="stable")
        random_ranks = np.argsort(rng.random(scores.shape), axis=0)
        fit["edge_axis_rank"] = ranks
        for rank, alpha in GRAPH:
            axis = projected/(vals+alpha)
            edge = axis @ (beta_edge*(ranks < rank))
            outputs[rank, alpha] = common[qs] + restore(edge, reliability, a, b, n)
            if controls:
                def restored(value, weights):
                    return common[qs] + restore(value, weights, a, b, n)
                outputs["uniform", rank, alpha] = restored(edge, uniform)
                outputs["shuffle_weight", rank, alpha] = restored(edge, reliability[np.random.default_rng(912).permutation(len(a))])
                outputs["random_axes", rank, alpha] = restored(axis @ (beta_edge*(random_ranks < rank)), reliability)
                outputs["same_map", rank, alpha] = restored(axis @ beta_edge, reliability)
                outputs["same_map_direct", rank, alpha] = common[qs] + axis @ beta
    outputs["common"] = common[qs]
    return outputs, fit


def tune(data, pool):
    ids, stage = data["ids"], data["stage"]
    group_loss = []
    for ident in np.unique(ids[pool]):
        train = pool[ids[pool] != ident]
        query = pool[(ids[pool] == ident) & np.isin(stage[pool], stage[train])]
        if len(query) == 0:
            continue
        y = np.nanmean(data["rep"][query], axis=2)
        def losses(output, options):
            out = []
            for key in options:
                err = output[key] - y
                out.append(np.mean((err-err.mean(1, keepdims=True))**2))
            return out
        measured, _ = fold(data, train, query, query)
        origin, _ = fold(data, train, query, query, "start")
        group_loss.append([losses(measured, GRAPH), losses(measured, DIRECT), losses(origin, DIRECT)])
    loss = np.mean(group_loss, axis=0)
    return [opts[int(np.argmin(row))] for row, opts in zip(loss, (GRAPH, DIRECT, DIRECT))], loss


def run(data, out):
    out.mkdir(parents=True, exist_ok=True)
    ids, stage = data["ids"], data["stage"]
    for f, (first, second) in enumerate(itertools.combinations(np.unique(ids), 2)):
        train = np.flatnonzero(~np.isin(ids, [first, second]))
        shared = sorted(set(stage[ids == first]) & set(stage[ids == second]) & set(stage[train]))
        if not shared:
            continue
        query = np.array([np.flatnonzero((ids == source) & (stage == phase)).item()
                          for phase in shared for source in (first, second)])
        donor = query.reshape(-1,2)[:, ::-1].ravel()
        (graph, direct, start), loss = tune(data, train)
        own, fit = fold(data, train, query, query, controls=True)
        swapped, _ = fold(data, train, query, donor)
        skipped, _ = fold(data, train, query, query, "skip")
        origin, _ = fold(data, train, query, query, "start")
        cols = dict(common=own["common"], origin_direct=origin[start], direct=own[direct],
                    graph=own[graph], swap=swapped[graph], skip=skipped[graph])
        for method in METHODS[6:]:
            cols[method] = own[(method, *graph)]
        np.savez_compressed(out/f"fold-{f:02}.npz", query=query, donor=donor, train=train, **cols)
        np.savez_compressed(out/f"fit-{f:02}.npz", **fit, validation_loss=loss,
                            selected=[GRAPH.index(graph), DIRECT.index(direct), DIRECT.index(start)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--pdo", type=Path, default=Path("PDO-input.npz"))
    parser.add_argument("--panels", nargs="+", default=["CHLA9", "A673", "PDO"])
    args = parser.parse_args()
    for panel in args.panels:
        run(load_panel(panel, args.pdo), args.out/panel)
        print(panel, flush=True)
