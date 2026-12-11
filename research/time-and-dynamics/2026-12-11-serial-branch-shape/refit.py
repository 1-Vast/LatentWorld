"""Fit late branch changes with the same fixed generator and regularization."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from branch_fit import menus
from serial_flow import balance, direct_features, evolve, fit_ridge, flow_features, load, training_set
from shape import H, VARIANTS, aggregate, evaluate


def clock_features(c, tt, tag, conf, lines):
    t0, y0, g = c.time[c.origin], c.count[c.origin], c.growth
    if tag == "direct_open":
        return direct_features(c, tt, t0, y0, g, lines, conf)
    return flow_features(c, tt-t0, evolve(c, tt, conf), tag, lines)


def matrix(branch, rows, feature):
    x, arms, t = [], [], []
    for c, a, times in rows:
        plans = [replace(c, pulse=branch["on"][:n]) for n in (1, 2)]
        cs = [feature(p, np.array(times)) for p in plans]
        x.append(np.diff(cs[1], axis=0)[0]-np.diff(cs[0], axis=0)[0])
        arms.append(a)
        i = c.time.searchsorted(times)
        np.testing.assert_array_equal(c.time[i], times)
        t.append(c.count[i[1]]-c.count[i[0]])
    assert len({tuple(u[2]) for u in rows}) == 1
    y = np.mean([v for v, a in zip(t, arms) if a == 1])-np.mean([v for v, a in zip(t, arms) if a == 0])
    return (np.mean(x, axis=0), y, branch["plate"])


def supported(branch):
    t_values = branch["decision"]+np.array([48.,96.])
    rows = []
    for c, a, ti, _ in branch["rows"]:
        nearest = abs(c.time[:, None]-t_values).argmin(axis=0)
        t = c.time[nearest]
        if (abs(t-t_values) > 5).any() or max(t) > 360.:
            continue
        if a == 0 and len(c.pulse) > 1 and c.pulse[1][0] <= t[1]:
            continue
        if a == 1 and c.pulse[1][1] >= t[0]:
            continue
        rows.append((c, a, ti, t))
    return rows if all(sum(a == k for _, a, _, _ in rows) >= 6 for k in (0, 1)) else []


def prepare(branches, feature, late):
    level, shape, matched_level = [], [], []
    for b, eligible in zip(branches, late):
        level.append(matrix(b, [r[:3] for r in b["rows"]], feature))
        if eligible:
            early = [r[:3] for r in eligible]
            matched_level.append(matrix(b, early, feature))
            shape.append(matrix(b, [(c, a, t) for c, a, _, t in eligible], feature))
    return level, shape, matched_level


def group_system(z, factor):
    x, y, p = zip(*z)
    return np.array(x), np.array(y), factor*balance(np.array(p), np.ones(len(z)))


def fit(train, branches, late, original):
    models, line = original["models"], original["lines"]
    output = {"shape": {}, "matched_level": {}}
    details = {}
    for name in (*VARIANTS, "direct_open"):
        m = models[name]
        conf = m["config"]
        def feature(c, tt):
            return clock_features(c, tt, name, conf, line)
        x, y, groups, w = training_set(train, lambda c, t, _t0, _y, _g: feature(c, t))
        factual = (x, y, .5*balance(groups,w))
        base, shape, control = prepare(branches, feature, late)
        base_system = group_system(base, .25)
        for target, support in (("shape", shape), ("matched_level", control)):
            X, Y, W = [np.concatenate(p) for p in zip(factual, base_system, group_system(support, .25))]
            beta = fit_ridge(X, Y, W, m["alpha"])
            output[target][name] = beta.tolist()
            details.setdefault(target, {})[name] = dict(loss=float(W @ (X@beta-Y)**2))
    return output, details


def main(source, prior_run, fixed_outcomes, out):
    out.mkdir(exist_ok=True, parents=True)
    ds = load(source/"panels/howard_trajectories.npz")
    train, test = ([c for c in ds if c.split == role] for role in ("train", "test"))
    assert not ({c.plate for c in train}&{c.plate for c in test})
    branches = menus(train)
    late = [supported(b) for b in branches]
    assert sum(bool(a) for a in late) == 9
    original = json.loads((source/"runs/frozen/summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((source/"panels/manifest.json").read_text(encoding="utf-8"))
    initial = json.loads(prior_run.read_text(encoding="utf-8"))["menus"]
    author = json.loads(fixed_outcomes.read_text(encoding="utf-8"))["menus"]
    output, details = fit(train, branches, late, original)
    (out/"weights.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    results = {}

    def summaries(menus):
        assert len(menus) == len(author) == 4
        ag = aggregate(menus)
        rows = {}
        for k in ("paired_linear", "paired_mode", "paired_feedback", "paired_memoryless", "paired_direct",
                  "anchor_exposure_capped", "anchor_time_capped", "zero_branch"):
            p = np.stack([z["scores"][k]["branch"] for z in menus])
            r = np.stack([a["main"]["corrected_log_branch"] for a in author])
            idx = np.searchsorted(H, (48.,96.))
            pd = np.diff(p[:, idx], axis=1).ravel()
            rd = np.diff(r[:, idx], axis=1).ravel()
            err = p-r
            rows[k] = {
                "raw_abs_branch_error_off_anchor": ag[k]["abs_branch_error"]["off_anchor"],
                "raw_factual_rmse_off_anchor": ag[k]["factual_rmse"]["off_anchor"],
                "raw_anchored_shape_error_off_anchor": ag[k]["anchored_shape_error"]["off_anchor"],
                "corrected_anchored_shape_error_off_anchor": float(abs(err-err[:, idx[:1]])[:, H!=48.].mean()),
                "post_withdrawal_change_mae_corrected": float(abs(pd-rd).mean()),
                "post_withdrawal_change_by_menu": pd.tolist(),
                "post_withdrawal_change_actual_corrected": rd.tolist(),
            }
        return rows
    results["old_level_fit"] = summaries(initial)
    for tag, weights in output.items():
        stored, scored = evaluate(test, manifest["menus"], original["models"], original["lines"], weights)
        (out/f"{tag}_predictions.json").write_text(json.dumps(stored, allow_nan=False)+"\n", encoding="utf8")
        results[tag] = summaries(scored)
    (out/"refit_scores.json").write_text(json.dumps(dict(results=results, training=details), indent=2,
                                                    allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:]))
