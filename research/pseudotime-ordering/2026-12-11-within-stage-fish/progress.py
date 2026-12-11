"""Matched within-stage RNA coordinates in six fully held-out FISH cultures."""

from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from fish_joint import ACTION, HISTORY, describe, read_cells, ridge_blocks, thresholds
from fish_midpoint import UNITS, verify_design
from teacher import fit_reference, project

HOURS = 14 * 24
MODES = ("marginal", "root", "geometry", "pc1")


def inputs(panel, train, threshold):
    nref = min(len(panel[i, a][0]) for i in train for a in range(2))
    bags = [panel[i, a][0] for i in train for a in range(2)]
    highlights = np.stack([
        b[np.random.default_rng([8127, i, a]).choice(len(b), nref, replace=False)]
        for b, (i, a) in zip(bags, ((i, a) for i in train for a in range(2)))
    ])
    stacked = highlights.reshape(-1, 3)
    scale = np.maximum(np.quantile(np.abs(stacked), .75, axis=0), 1e-8)
    reference = fit_reference(np.arcsinh(stacked / scale), np.tile(np.repeat([0, 1], nref), len(train)))
    scores = describe(panel, threshold)[0]
    markers = np.concatenate((scores[..., 3:4] + scores[..., 4:5], scores[..., :3]), axis=-1)
    within = np.empty((len(UNITS), 2, 3))
    raw = []
    support = []
    pc_x = np.sort(reference["train_projection"][:, 0])
    for i in range(len(UNITS)):
        row = []
        for a in range(2):
            values = np.arcsinh(panel[i, a][0] / scale)
            f, oos = project(values, reference)
            proj = ((values - reference["mean"]) / reference["scale"]) @ reference["axes"][:, 0]
            rank = (np.searchsorted(pc_x, proj, side="right") + .5) / (len(pc_x) + 1)
            within[i, a] = [f[0, 0], f[1, 0], rank.mean()]
            row.append(np.r_[scores[i, a, :4], np.quantile(values, [.25, .5, .75], axis=0).ravel(),
                             values.mean(0), values.std(0)])
            support.append([int(UNITS[i]), a, oos])
        raw.append(row)
    return scores[:, :2, :4], within, np.array(raw), markers, reference, support


def standardized(features, train):
    center = features[train].mean(0)
    shift = features - center
    scale = np.maximum(np.sqrt(np.mean(shift[train] ** 2, axis=(0, 1))), 1e-8)
    return shift / scale


def propagate(state, eq, hours):
    weight = np.exp2(-hours / HOURS)
    return weight * state + (1 - weight) * eq


def shared_flow(features, observed, target, train, test, swap=False):
    x = standardized(features, train)
    if swap:
        x[test, :, -1] = x[test[::-1], :, -1]
    origin = observed[test][:, HISTORY]
    cut_mean = observed[train].mean(0)[HISTORY]
    target_mean = target[train].mean(0)
    resid = target[train] - target_mean - .5 * (observed[train][:, HISTORY] - cut_mean)
    blocks = []
    for a in range(2):
        route = ACTION == a
        blocks.append((x[train][:, HISTORY[route]].reshape(-1, x.shape[-1]),
                       resid[:, route].reshape(-1, resid.shape[-1])))
    weights, df = ridge_blocks(blocks)
    residual = np.stack([x[test, h] @ weights[a] for h, a in zip(HISTORY, ACTION)], axis=1)
    eq = 2 * (target_mean + residual) - cut_mean
    mid = propagate(origin, eq, HOURS / 2)
    prediction = propagate(mid, eq, HOURS / 2)
    np.testing.assert_allclose(prediction, propagate(origin, eq, HOURS), atol=1e-13, rtol=0)
    return prediction, dict(origin=origin, equilibrium=eq, mid=mid,
                            weights=np.stack(weights), df=df)


def contrast(y):
    return y[..., 2, :] - y[..., 0, :]


def compare_folds(panels, budget, other, hide):
    panel, score = panels[budget], panels[other]
    test = np.asarray(hide)
    train = np.array([i for i in range(len(UNITS)) if i not in test])
    threshold = thresholds(panel, train)
    common, coord, raw, observed, reference, support = inputs(panel, train, threshold)
    score_summary = describe(score, threshold)[0]
    score_markers = np.concatenate((score_summary[..., 3:4] + score_summary[..., 4:5],
                                    score_summary[..., :3]), axis=-1)
    target = score_markers[:, 2:]
    truth = contrast(target[test])
    split = "leave_two" if len(test) == 2 else "leave_one"
    forecasts = {}
    dynamics = {}
    for j, name in enumerate(MODES):
        features = common if name == "marginal" else np.dstack((common, coord[..., j-1]))
        end, dynamics[name] = shared_flow(features, observed[:, :2], target, train, test)
        forecasts[name] = contrast(end)
        if split == "leave_two" and name != "marginal":
            end, dynamics[name+"_swap"] = shared_flow(features, observed[:, :2], target, train, test, swap=True)
            forecasts[name+"_swap"] = contrast(end)
    route_mean = np.broadcast_to(contrast(target[train].mean(0)), truth.shape)
    forecasts["route_mean"] = route_mean
    broad = standardized(raw, train)[:, 1]
    mean = contrast(target[train]).mean(0)
    (weight,), df = ridge_blocks([(broad[train], contrast(target[train])-mean)])
    forecasts["raw_direct"] = mean+broad[test]@weight
    return dict(budget=budget, split=split, held=[UNITS[i] for i in test], truth=truth,
                predictions=forecasts, dynamics=dynamics, direct_coefficient=weight, direct_df=df,
                coordinates=coord[test, 1], source_train_mean=coord[train, 1].mean(0),
                support=[v for v in support if v[0] in [UNITS[i] for i in test]],
                threshold=threshold, root_cells=reference["root_size"], graph_cells=len(reference["root_dist"]),
                graph_neighbors=reference["graph_neighbors"])


def summarize(rows):
    out = {}
    for label, budget in (("full", ("all",)), ("half", ("A", "B"))):
        for split in ("leave_one", "leave_two"):
            records = [r for r in rows if r["split"] == split and r["budget"] in budget]
            if not records:
                continue
            squared = {k: {} for k in records[0]["predictions"]}
            for r in records:
                for k, p in r["predictions"].items():
                    for i, u in enumerate(r["held"]):
                        er = (p[i]-r["truth"][i])**2
                        squared[k].setdefault(u, []).append(er)
            table = {}
            for k, entries in squared.items():
                loss = {u: np.mean(e, axis=0) for u, e in entries.items()}
                total = np.mean(list(loss.values()), axis=0)
                table[k] = dict(branch_q=float(np.sqrt(total[0])), branch_marker=float(np.sqrt(total[1:].mean())),
                                by_culture_q={u: float(np.sqrt(e[0])) for u, e in loss.items()})
            out[f"{label}_{split}"] = table
    residual = []
    for b in ("A", "B"):
        residual.append(np.concatenate([v["coordinates"]-v["source_train_mean"]
                         for v in rows if v["budget"] == b and v["split"] == "leave_one"]))
    a, b = residual
    norm = .5 * np.mean(a**2+b**2, axis=0)
    out["split_half_energy_fraction"] = (np.mean(a*b, axis=0)/np.maximum(norm, 1e-15)).tolist()
    return out


def main(workbook, audit, output):
    verify_design(workbook, json.loads(audit.read_text()))
    panels, count, _ = read_cells(workbook)
    rows = []
    for budget, other in (("all", "all"), ("A", "B"), ("B", "A")):
        for i in range(len(UNITS)):
            rows.append(compare_folds(panels, budget, other, (i,)))
        for pair in combinations(range(len(UNITS)), 2):
            rows.append(compare_folds(panels, budget, other, pair))
    result = dict(cultures=list(UNITS), half_cells=count, main=summarize(rows))
    output.mkdir(parents=True, exist_ok=True)
    def encode(v):
        if isinstance(v, (np.generic, np.ndarray)):
            return v.tolist()
        raise TypeError(type(v))

    (output/"results.json").write_text(json.dumps(result, indent=2, default=encode, allow_nan=False)+"\n")
    (output/"predictions.json").write_text(json.dumps(rows, default=encode, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
