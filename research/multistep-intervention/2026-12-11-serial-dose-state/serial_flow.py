"""Fit a composable two-coordinate count flow on shallow schedules, then test deeper branches."""

import argparse
from dataclasses import dataclass, replace
from itertools import product
import json
from pathlib import Path

import numpy as np


@dataclass
class Culture:
    plate: str
    line: str
    well: str
    split: str
    pulse: tuple
    dose: float
    time: np.ndarray
    count: np.ndarray
    origin: int
    growth: float


def load(path):
    cultures = []
    with np.load(path, allow_pickle=False) as f:
        for j, (l, r) in enumerate(zip(f["offset"][:-1], f["offset"][1:])):
            t, count = f["time_h"][l:r], f["count"][l:r]
            n = int(f["n_pulses"][j])
            pulses = tuple(zip(f["on_h"][j, :n], f["off_h"][j, :n]))
            assert np.all(np.diff(t) > 0) and np.all(count >= 0)
            assert all(a < b for a, b in pulses)
            assert all(pulses[i][1] <= pulses[i+1][0] for i in range(len(pulses) - 1))
            prior = np.flatnonzero((t < 0) & (t >= -30))
            if len(prior) < 2 or t[prior[-1]] - t[prior[0]] < 3:
                continue
            y = np.log1p(count)
            g = np.polyfit(t[prior] / 24, y[prior], 1)[0]
            cultures.append(Culture(*(str(f[k][j]) for k in ("plate", "line", "well", "split")),
                                    pulses, float(f["dose_nm"][j]) / 100., t, y, prior[-1], g))
    assert len({(x.plate, x.well) for x in cultures}) == len(cultures)
    return cultures


def interval(values, u, h, tau):
    a, b, interaction, r = values
    weighted = -np.expm1(-h / tau) * tau
    integral = u * h + (r - u) * weighted
    out = np.array([a + u*h, b + integral, interaction + u*integral, u + (r-u)*np.exp(-h/tau)])
    return out


def evolve(culture, times, rates, start=0., state=None):
    times = np.asarray(times, dtype=float)
    assert np.all(times >= start)
    state = np.zeros(4) if state is None else state.copy()
    stop = float(times.max())
    edges = {v for pair in culture.pulse for v in pair if start < v < stop}
    time_grid = sorted(set(times) | edges)
    recorded = {}
    for t in time_grid:
        mid = (start + t) / 2
        u = culture.dose if any(left <= mid < right for left, right in culture.pulse) else 0.
        state = interval(state, u, t-start, rates[0] if u > 0. else rates[1])
        recorded[t] = state
        start = t
    return np.array([recorded[t] for t in times])


def line_features(x, line, lines):
    return np.column_stack([x] + [(line == name) * x for name in lines])


def flow_features(culture, age, exposure, variant, lines):
    t = np.asarray(age) / 24
    baseline = [t, t * culture.growth, t * culture.count[culture.origin], exposure[:, 0] / 24]
    if variant != "memoryless":
        baseline.append(exposure[:, 1] / 24)
    if variant == "feedback":
        baseline.append(exposure[:, 2] / 24)
    return line_features(np.column_stack(baseline), culture.line, lines)


def convolution(culture, times, tau):
    times = np.asarray(times, dtype=float)
    exposure, recovered, memory = (np.zeros(len(times)) for _ in range(3))
    for on, off in culture.pulse:
        x = np.maximum(times - on, 0.)
        y = np.maximum(times - off, 0.)
        decay = tau * (np.expm1(-x / tau) - np.expm1(-y / tau))
        exposure += culture.dose * (x-y)
        recovered += culture.dose * (x-y+decay)
        memory -= culture.dose * decay / tau
    return np.column_stack((exposure, recovered, memory))


def direct_features(culture, times, start, y0, g, lines, config):
    rates, nonlinear = config
    duration = (np.asarray(times) - start) / 24
    pair_time = np.r_[max(0., start), times]
    paths = [convolution(culture, pair_time, tau) for tau in rates]
    exposure = (paths[0][1:, 0] - paths[0][0, 0]) / 24
    residual = [(a[1:, 1] - a[0, 1]) / 24 for a in paths]
    cols = [duration, duration*g, duration*y0, exposure, exposure*g, *residual]
    if nonlinear:
        cols.extend((exposure**2, exposure*residual[1], exposure*paths[1][0, 2], duration*paths[1][0, 2]))
    return line_features(np.column_stack(cols), culture.line, lines)


def training_set(items, feature, conditional=False):
    x, y, labels, weights = [], [], [], []
    for item in items:
        times = item.time
        if not conditional:
            use = np.flatnonzero((times >= 0) & (times <= 360))
            _, first = np.unique(np.floor(times[use] / 12), return_index=True)
            ids = use[first]
            xv = feature(item, times[ids], times[item.origin], item.count[item.origin], item.growth)
            yv = item.count[ids] - item.count[item.origin]
        else:
            windows = []
            for t in np.arange(0, min(times[-1] - 52, 320), 12):
                k = np.searchsorted(times, t, "right") - 1
                p = np.searchsorted(times, t - 24, "left")
                end = np.argmin(abs(times - (times[k] + 49)))
                if k > p and 12 <= times[k] - times[p] <= 25 and abs(times[end] - times[k] - 49) <= 5:
                    g = (item.count[k] - item.count[p]) / ((times[k] - times[p]) / 24)
                    v = feature(item, times[[end]], times[k], item.count[k], g)[0]
                    windows.append((v, item.count[end] - item.count[k]))
            if not windows:
                continue
            xv, yv = zip(*windows)
        if len(yv):
            x.extend(xv)
            y.extend(yv)
            labels.extend([item.plate] * len(yv))
            weights.extend([1 / len(yv)] * len(yv))
    return np.array(x), np.array(y), np.array(labels), np.array(weights)


def fit_ridge(features, actual, weight, alpha):
    scale = np.maximum(np.sqrt(weight @ (features**2)), 1e-6)
    x = features / scale
    gram = (x.T * weight) @ x
    return np.linalg.solve(gram + alpha * np.eye(len(gram)), x.T @ (weight * actual)) / scale


def balance(plate, weight):
    w = weight.copy()
    for p in set(plate):
        mask = plate == p
        w[mask] /= w[mask].sum()
    return w / len(set(plate))


def fitted(items, choices, conditional=False):
    selected, table = None, []
    for label, feature in choices:
        x, y, plate, weight = training_set(items, feature, conditional)
        assert set(plate) == {j.plate for j in items}
        for lam in (.001, .01, .1, 1.):
            cv = []
            for held in sorted(set(plate)):
                train = plate != held
                coef = fit_ridge(x[train], y[train], balance(plate[train], weight[train]), lam)
                cv.append(float(np.average((x[~train] @ coef - y[~train])**2, weights=weight[~train])))
            score = float(np.sqrt(np.mean(cv)))
            table.append(dict(config=label, alpha=lam, cv_rmse=score, plate_mse=cv))
            if selected is None or score < selected["cv_rmse"]:
                selected = dict(table[-1], coef=fit_ridge(x, y, balance(plate, weight), lam), feature=feature)
    assert selected is not None
    return selected, table


def build(items):
    lines = sorted({row.line for row in items})
    grid = (12., 24., 48., 96.)
    models = {}
    for variant in ("memoryless", "linear", "mode", "feedback"):
        ts = [(24., 24.)] if variant == "memoryless" else (
            [(t, t) for t in grid] if variant == "linear" else list(product(grid, grid)))

        def via(rates):
            return lambda c, t, t0, y0, g: flow_features(c, t-t0, evolve(c, t, rates), variant, lines)

        choices = [(rates, via(rates)) for rates in ts]
        model, cv = fitted(items, choices)
        del model["feature"]
        models[variant] = dict(model, cv=cv)
    clocks = ((12., 24., 48.), (12., 24., 96.), (12., 24., 120.), (12., 48., 96.),
              (12., 48., 120.), (12., 96., 120.), (24., 48., 96.), (24., 96., 120.))
    direct = [(config, lambda c, t, t0, y0, g, config=config: direct_features(c, t, t0, y0, g, lines, config))
              for config in product(clocks, (False, True))]
    for name, condition in (("direct_open", False), ("direct_update", True)):
        model, cv = fitted(items, direct, condition)
        del model["feature"]
        models[name] = dict(model, cv=cv)
    return models, lines


def cut_indices(culture, decision, horizon):
    t = culture.time
    k = np.searchsorted(t, decision, "left") - 1
    p = np.searchsorted(t, t[k] - 24., "left")
    end = np.argmin(abs(t - (decision + horizon)))
    if not (culture.origin < p < k < end and decision - t[k] <= 9 and
            abs(t[end] - (decision + horizon)) <= 5 and t[k] - t[p] >= 15):
        raise ValueError(f"Unsupported clocks for {culture.plate} {culture.well} at {decision}")
    return p, k, end


def forecast(culture, plans, decision, idx, models, lines):
    p, k, end = idx
    t, y = culture.time, culture.count
    cut, finish = t[k], t[end]
    prior = [t[p], cut]
    plan = [t[end]]
    predictions = [{}, {}]
    for variant in ("memoryless", "linear", "mode", "feedback"):
        model = models[variant]
        rates, coef = model["config"], model["coef"]
        cov = evolve(culture, prior, rates)
        state = cov[1].copy()
        restored = state.copy()
        restored[3] = 0
        versions = {variant: state, variant + "_skip": restored}
        if variant != "memoryless":
            k_off = rates[1]
            look = cut - t[p]
            intersect = any(max(t[p], a) < min(cut, b) for a, b in culture.pulse)
            if intersect:
                raise ValueError(f"Observation window includes exposure at {culture.plate} {decision}")
            prior_pred = flow_features(culture, np.array([look]), cov[1:]-cov[:1], variant, lines)[0] @ coef
            n_base = 6 if variant == "feedback" else 5
            eff = coef[4] + coef[n_base * (1 + lines.index(culture.line)) + 4]
            denom = eff * k_off * np.expm1(look / k_off) / 24
            updated = state.copy()
            if abs(denom) > 1e-7:
                updated[3] = np.clip(state[3] + .5 * (y[k]-y[p]-prior_pred) / denom, 0, culture.dose)
            versions[variant + "_updated"] = updated
        for arm, predictions_on_arm in zip(plans, predictions):
            for method, initial in versions.items():
                later = evolve(arm, plan, rates, start=cut, state=initial)
                if method == variant:
                    np.testing.assert_allclose(evolve(arm, [finish], rates), later, atol=1e-10, rtol=0)
                    if variant == "linear":
                        expanded = convolution(arm, [cut, finish], rates[0])
                        np.testing.assert_allclose((later - initial)[0, :2], expanded[1, :2] - expanded[0, :2],
                                                   atol=1e-10, rtol=0)
                features = flow_features(culture, np.array([finish - cut]), later - initial, variant, lines)
                predictions_on_arm[method] = float(features[0] @ coef)
    model = models["direct_open"]
    fc = direct_features(culture, [cut], t[culture.origin], y[culture.origin], culture.growth, lines, model["config"])
    update = models["direct_update"]
    growth = (y[k]-y[p]) / ((cut-t[p]) / 24)
    for arm, preds in zip(plans, predictions):
        fx = direct_features(arm, [finish], t[culture.origin], y[culture.origin], culture.growth, lines,
                             model["config"])
        preds["direct_open"] = float((fx[0]-fc[0]) @ model["coef"])
        fu = direct_features(arm, [finish], cut, y[k], growth, lines, update["config"])
        preds["direct_update"] = float(fu[0] @ update["coef"])
        preds["zero"] = 0.
    return predictions


def evaluate(cultures, menus, models, lines):
    outputs, by_menu = [], []
    for menu in menus:
        cut, horizon = menu["cut_h"], menu["horizon_h"]
        arms = [menu["stop_pulses"], menu["redose_pulses"]]
        allowed = [c for c in cultures if c.plate == menu["plate"] and len(c.pulse) in arms]
        active = [c for c in allowed if len(c.pulse) == arms[1]]
        assert len(allowed) and len(active) and len(allowed) > len(active)
        canonical = active[0]
        np.testing.assert_allclose(canonical.pulse[-1][0], cut, atol=1e-6, rtol=0)
        for c in allowed:
            np.testing.assert_allclose(c.pulse, canonical.pulse[:len(c.pulse)], atol=1e-6, rtol=0)
            assert c.dose == canonical.dose
        local = []
        for c in allowed:
            ix = cut_indices(c, cut, horizon)
            plans = [replace(c, pulse=canonical.pulse[:n]) for n in arms]
            # Every well contributes both predictions from the same pre-first data
            # and common predecision clock. Observed arms only enter scoring.
            f0, f1 = forecast(plans[0], plans, cut, ix, models, lines)
            p, k, end = ix
            observed = float(c.count[end] - c.count[k])
            act = int(len(c.pulse) == arms[1])
            local.append((act, observed, f0, f1))
            outputs.append(dict(menu=f"{c.plate}/{arms[1]}", plate=c.plate, well=c.well, act=act, observed=observed,
                                past_h=c.time[p], actual_cut_h=c.time[k], target_h=c.time[end], stop=f0, redose=f1))
        actual = [float(np.mean([y for a, y, _, _ in local if a == i])) for i in (0, 1)]
        diff = actual[1] - actual[0]
        scores = {}
        for method in local[0][2]:
            d = float(np.mean([b[method] - a[method] for _, _, a, b in local]))
            factual = [float(np.mean([(o-[a, b][action][method])**2
                                      for action, o, a, b in local if action == i])) for i in (0, 1)]
            score = diff if d < 0 else (-diff if d > 0 else abs(diff) * .5)
            scores[method] = dict(branch=d, abs_branch_error=abs(d-diff),
                                  factual_rmse=float(np.sqrt(np.mean(factual))), regret=max(0., score))
        by_menu.append(dict(menu, observed=diff, counts=[sum(a == i for a, *_ in local) for i in (0, 1)], scores=scores))
    return outputs, by_menu


def run(args):
    all_cultures = load(args.dataset)
    train = [j for j in all_cultures if j.split == "train"]
    test = [j for j in all_cultures if j.split == "test"]
    assert len({j.plate for j in train}) == 6
    assert len({j.plate for j in test}) == 2
    assert not {j.plate for j in train} & {j.plate for j in test}
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    models, lines = build(train)
    rows, menus = evaluate(test, manifest["menus"], models, lines)
    scores = {}
    for m in menus[0]["scores"]:
        per_plate = {}
        for plate in sorted({x["plate"] for x in menus}):
            q = [x["scores"][m] for x in menus if x["plate"] == plate]
            per_plate[plate] = {key: float(np.mean([r[key] for r in q])) for key in
                                ("abs_branch_error", "factual_rmse", "regret")}
        scores[m] = dict(plate_mean={k: float(np.mean([v[k] for v in per_plate.values()]))
                                    for k in next(iter(per_plate.values()))}, per_plate=per_plate)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "predictions.json").write_text(json.dumps(rows, allow_nan=False) + "\n", encoding="utf-8")
    for m in models.values():
        m["coef"] = m["coef"].tolist()
    report = dict(training_wells=len(train), test_wells=len(test), lines=lines,
                  menus=menus, scores=scores, models=models)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "manifest", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    run(p.parse_args())
