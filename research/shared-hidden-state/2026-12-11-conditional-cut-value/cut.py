"""Audit within-pair branch skill after common response cancels."""

import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from fish_joint import ACTION, HISTORY, UNITS, describe, q_value, read_cells, ridge_blocks, thresholds, verify_design


HOURS = 336.


def encode(x, mode):
    vehicle, dex = x[:, 0, :4], x[:, 1, :4]
    if mode == "marginal":
        return x[..., :4]
    if mode == "vehicle":
        return np.stack((vehicle, vehicle), axis=1)
    if mode == "residual":
        return np.stack((np.zeros_like(vehicle), dex - vehicle), axis=1)
    return np.stack((np.column_stack((vehicle, vehicle)), np.column_stack((dex, vehicle))), axis=1)


def scaled(x, train):
    origin = x[train].mean(axis=0)
    centered = x - origin
    rms = np.sqrt(np.mean(centered[train]**2, axis=(0, 1)))
    rms[rms < 1e-12] = 1.
    return centered/rms, origin, rms


def advance(p, attractor, hours):
    return attractor + np.exp2(-hours/HOURS)*(p-attractor)


def branch(end):
    return end[..., 2]-end[..., 0]


def fit_cut(early, end, train, test, mode, observed):
    x, origin, scale = scaled(encode(early, mode), train)
    mu = end[train].mean(0)
    cut_mu = observed[train].mean(0)[HISTORY]
    anchor = observed[test][:, HISTORY]
    target = end[train] - mu - 0.5*(observed[train][:, HISTORY]-cut_mu)
    blocks = []
    for a in (0, 1):
        r = np.flatnonzero(ACTION == a)
        blocks.append((x[train][:, HISTORY[r]].reshape(-1, x.shape[-1]), target[:, r].ravel()))
    weights, edf = ridge_blocks(blocks)
    delta = np.stack([x[test, h] @ weights[a] for h, a in zip(HISTORY, ACTION)], axis=1)
    attractor = 2*(mu+delta)-cut_mu
    mid = advance(anchor, attractor, HOURS/2)
    forecast = advance(mid, attractor, HOURS/2)
    np.testing.assert_allclose(forecast, advance(anchor, attractor, HOURS), atol=1e-12, rtol=0)

    y = branch(end[train])
    x_dex = x[:, 1]
    (w_direct,), direct_edf = ridge_blocks([(x_dex[train], y-y.mean())])
    direct = y.mean()+x_dex[test]@w_direct
    return forecast, direct, dict(anchor=anchor, equilibrium=attractor, midpoint=mid,
                                  scales=scale, origin=origin, weights=weights, edf=edf,
                                  direct_weight=w_direct, direct_edf=direct_edf, direct_offset=y.mean())


def evaluate(panels, budget, score_budget, pair):
    test = np.asarray(pair)
    train = np.array([i for i in range(len(UNITS)) if i not in pair])
    gate = thresholds(panels[budget], train)
    use = describe(panels[budget], gate)[0]
    true = describe(panels[score_budget], gate)[0]
    endpoints = q_value(true)[:, 2:]
    cut = q_value(true)[:, :2]
    observed = np.asarray(use[:, :2, 3] + use[train, :2, 4].mean(0))
    predictions = {"route_mean": np.repeat(branch(endpoints[train]).mean(), len(test))}
    detailed = {}
    for mode in ("marginal", "vehicle", "residual", "paired"):
        forecast, direct, model = fit_cut(use[:, :2], endpoints, train, test, mode, observed)
        predictions[mode + "_flow"] = branch(forecast)
        predictions[mode + "_direct"] = direct
        predictions[mode + "_direct_shrunk"] = model["direct_offset"] + 0.5*(direct-model["direct_offset"])
        predictions[mode + "_flow_swapped"] = branch(forecast)[::-1]
        detailed[mode] = dict(model=model, endpoint=forecast, cut=observed[test], direct=direct)
    return dict(held=[UNITS[i] for i in test], budget=budget, thresholds=gate, truth=branch(endpoints[test]),
                endpoints=endpoints[test], cut_truth=cut[test], source_rows=train,
                predictions=predictions, detailed=detailed)


def summary(rows):
    y = np.array([r["truth"] for r in rows])
    yp = y[:, 0]-y[:, 1]
    out = {}
    for model in rows[0]["predictions"]:
        p = np.stack([r["predictions"][model] for r in rows])
        pp = p[:, 0]-p[:, 1]
        rmse = float(np.sqrt(np.mean((p-y)**2)))
        contrast = float(np.sqrt(np.mean((pp-yp)**2)))
        wrong = ((p[:, ::-1]-y)**2).mean(1)
        right = ((p-y)**2).mean(1)
        np.testing.assert_allclose(wrong-right, pp*yp, atol=1e-12, rtol=0)
        oriented = np.sign(yp)*pp
        omitted = {}
        for culture in UNITS:
            keep = [culture not in r["held"] for r in rows]
            omitted[str(culture)] = float(np.sqrt(np.mean((pp[keep]-yp[keep])**2)))
        out[model] = dict(branch_rmse=rmse, difference_rmse=contrast,
                          ordered=int(np.count_nonzero(oriented > 1e-12)), pairs=len(rows),
                          own_gain=float(np.mean(wrong-right)), calibrated_gain=float(np.mean(2*pp*yp-pp**2)),
                          omit_culture=omitted)
        mode, _, source = model.partition("_")
        if source == "flow":
            end = np.stack([r["detailed"][mode]["endpoint"] for r in rows])
            current = np.stack([r["detailed"][mode]["cut"] for r in rows])[..., HISTORY]
            true_end = np.stack([r["endpoints"] for r in rows])
            true_cut = np.stack([r["cut_truth"] for r in rows])[..., HISTORY]
            out[model]["endpoint_rmse"] = float(np.sqrt(np.mean((end-true_end)**2)))
            out[model]["change_rmse"] = float(np.sqrt(np.mean((end-current-true_end+true_cut)**2)))
    return out


def serialize(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main(workbook, audit, out):
    verify_design(workbook, json.loads(audit.read_text(encoding="utf-8")))
    panels, n, _ = read_cells(workbook)
    setting = {"full": (("all", "all"),), "half": (("A", "B"), ("B", "A"))}
    rows_by_budget = {name: [evaluate(panels, budget, score, p)
                             for budget, score in views for p in combinations(range(len(UNITS)), 2)]
                      for name, views in setting.items()}
    scores = {name: summary(rows) for name, rows in rows_by_budget.items()}
    out.mkdir(parents=True, exist_ok=True)
    (out/"scores.json").write_text(json.dumps(dict(cultures=UNITS, cells_per_half=n, scores=scores),
                                             indent=2, default=serialize)+"\n", encoding="utf-8")
    (out/"forecasts.json").write_text(json.dumps(rows_by_budget, default=serialize,
                                                 allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
