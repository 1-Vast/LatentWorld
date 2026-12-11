"""Shared physical-time flow for real cut-age and recombined-action prediction."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook
from scipy.linalg import expm, expm_frechet
from scipy.optimize import minimize


SHEETS = ("Initial Exp Series", "Test Exp Series")
NAMES = ("EPI", "Tr", "AN", "PN", "M", "CE", "UT")
CONTINUE = "CHIR 2-5"
FATES = len(NAMES)
MASK = ~np.eye(FATES, dtype=bool)
HORIZONS = (12, 24)
CONDITIONS = [(c, f, p) for c in (0, 1) for f, p in ((0, 0), (1, 0), (0, 1))]
PREDICTION_D = "Prediction 2 Exp Series"
PROJECTION = np.eye(4)[[3, 3, 3, 0, 1, 2, 3]]
SHA = "9f40527177b83e44e1af121b358149ba16e9b983a67da7c7c4325bb6500cd4e7"


def hours(day):
    return int(round((float(day) - 2) * 24))


def normalize(x):
    z = np.maximum(x, 1e-12)
    return z / z.sum(axis=-1, keepdims=True)


def table(sheet, use_right):
    rows = list(sheet.values)
    keys = rows[0]
    result = defaultdict(dict)
    alternate = sheet.title == "Test Exp Series"
    if sheet.title == PREDICTION_D:
        protocol, stamp, lo, hi = 9, 10, 11, 15
    elif use_right:
        protocol, stamp, lo, hi = (15, 16, 17, 24) if alternate else (13, 14, 15, 22)
    else:
        protocol, stamp, lo, hi = 0, 1, 2, 14 if alternate else 12
    assay = ("PN", "M", "CE", "UT") if sheet.title == PREDICTION_D else NAMES
    columns = [assay.index({"EM": "M", "LM": "M", "Unclassified": "UT"}.get(k, k)) for k in keys[lo:hi]]
    for raw in rows[1:]:
        if isinstance(raw[protocol], str) and raw[protocol].strip():
            label = raw[protocol].strip()
        if not isinstance(raw[stamp], str) or not raw[stamp].startswith("Day "):
            continue
        assert label and all(isinstance(x, (float, int)) for x in raw[lo:hi])
        bins = np.zeros(len(assay))
        np.add.at(bins, columns, raw[lo:hi])
        assert abs(bins.sum() - 1) < 2e-9
        result[label][hours(raw[stamp][4:])] = bins
    return dict(result)


def source_plan(name, include_pd):
    if name == "No CHIR":
        return (0, 24, 999)
    m = re.fullmatch(r"CHIR 2-(2.5|3|3.5|4|5)", name)
    if m:
        return (hours(m[1]), 24, 999)
    m = re.fullmatch(r"CH 2-5 FGF 0-(3|3.5|4|4.5|5)", name)
    if m:
        f = hours(m[1])
        if f == 72:
            return (72, f, 999)
        if include_pd:
            return (72, f, f)


def training(data, held_age, pd_age=None):
    grouped = defaultdict(dict)
    for name, track in data.items():
        plan = source_plan(name, pd_age is not None)
        if plan is None or (plan[0] < 72 and plan[0] == held_age) or plan[2] == pd_age:
            continue
        prior = ()
        for t in range(0, 72, 12):
            a, b = track[t], track[t + 12]
            state = tuple(int(s <= t < e) for s, e in ((0, plan[0]), (0, plan[1]), (plan[2], 999)))
            prior += (state,)
            identity = tuple(np.round(np.r_[a, b], 13))
            grouped[prior][identity] = a, b, state
    rows = [(a, b, state, 1 / len(choices)) for choices in grouped.values()
            for a, b, state in choices.values()]
    x, y, lab, weights = zip(*rows)
    return np.array(x), np.array(y), np.array([CONDITIONS.index(v) for v in lab]), np.array(weights)


def fit_q(rows, include_pd):
    x, y, lab, weight = rows
    amp = np.column_stack([np.ones(len(CONDITIONS)), CONDITIONS])
    if not include_pd:
        amp = amp[:, :-1]
    count = MASK.sum()
    prior = np.zeros((amp.shape[1], count))
    prior[0] = np.log(.08)
    weight = weight / weight.sum() / FATES

    def form(flat):
        z = flat.reshape(prior.shape)
        q = np.zeros((len(amp), FATES, FATES))
        q[:, MASK] = np.exp(amp @ z)
        q -= np.eye(FATES) * q.sum(axis=2)[..., None]
        return q

    def loss(flat):
        q = form(flat)
        penalty = flat - prior.ravel()
        val = .003 * np.mean(penalty**2)
        partial = np.zeros((len(q), count))
        for i in np.unique(lab):
            selected = lab == i
            step = .5 * q[i]
            p = expm(step)
            e = x[selected] @ p - y[selected]
            val += np.sum(weight[selected, None] * e**2)
            g = x[selected].T @ (2 * weight[selected, None] * e)
            G = .5 * expm_frechet(step.T, g, compute_expm=False)
            partial[i] = (G - np.diag(G)[:, None])[MASK] * q[i][MASK]
        grad = (amp.T @ partial).ravel() + .006 / len(flat) * penalty
        return val, grad

    start = prior.ravel()
    gradient = loss(start)[1]
    selectors = np.linspace(0, len(start) - 1, 7, dtype=int)
    for idx in selectors:
        eps = np.zeros_like(start)
        eps[idx] = 1e-5
        diff = (loss(start + eps)[0] - loss(start - eps)[0]) / 2e-5
        assert abs(diff - gradient[idx]) < 1e-8
    limits = [(-9, 2.5)] * count + [(-3., 3.)] * (len(start) - count)
    fitted = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=limits,
                      options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 300})
    assert fitted.success, fitted.message
    return form(fitted.x), float(fitted.fun)


class Transfer:
    def __init__(self, q, tempo=1., threshold=None):
        self.q = q
        self.tempo = tempo
        self.threshold = threshold
        self.maps = {}

    def pieces(self, start, end, plan, clear=False):
        ch, fg, pd = plan
        effective = ch if self.threshold is None or clear else ch + max(0, ch - self.threshold)
        breaks = [start, *sorted({t for t in (24, effective, fg, pd) if start < t < end}), end]
        for a, b in zip(breaks[:-1], breaks[1:]):
            state = (int(a < effective), int(a < fg), int(a >= pd))
            scale = self.tempo if a >= 24 else 1.
            yield (CONDITIONS.index(state), float((b - a) * scale / 24))

    def push(self, p, start, end, plan, clear=False):
        for k in self.pieces(start, end, plan, clear=clear):
            if k not in self.maps:
                self.maps[k] = expm(k[1] * self.q[k[0]])
            p = p @ self.maps[k]
        return p

    def branches(self, x, cut, clear=False):
        return np.array([[self.push(x, cut, cut + h, (t, 24, 999), clear) for h in HORIZONS]
                         for t in (cut, 72)])


def eligible_cuts(data, held_age):
    return [c for c in (12, 24, 36, 48) if c != held_age and f"CHIR 2-{2 + c / 24:g}" in data]


def off_name(cut):
    return f"CHIR 2-{2 + cut / 24:g}"


def observed(data, cut):
    return np.array([[data[name][cut + h] for h in HORIZONS] for name in (off_name(cut), CONTINUE)])


def calibrate(q, source, cut):
    ages = eligible_cuts(source, cut)
    target = np.stack([observed(source, a) for a in ages])

    def value(flow):
        p = np.array([flow.branches(flow.push(source[CONTINUE][0], 0, a, (72, 24, 999)), a) for a in ages])
        return np.mean((p - target)**2)

    grid = [(float(np.exp(t)), value(Transfer(q, tempo=float(np.exp(t)))) + .002 * t**2)
            for t in np.linspace(-1, 1, 41)]
    delay = [(None, value(Transfer(q)), 0)]
    delay += [(t, value(Transfer(q, threshold=t)), 1) for t in range(0, 37, 6)]
    clock = min(grid, key=lambda v: v[1])[0]
    threshold = min(delay, key=lambda v: (v[1], v[2]))[0]
    return clock, threshold, {"tempo_grid": grid, "delay_grid": delay}


def baseline(source, cut, observed_state=None, origin=None):
    ages = eligible_cuts(source, cut)
    curves = np.stack([observed(source, a) for a in ages])
    interp = np.array([np.interp(cut, ages, curves[:, 0, i, j]) for i in range(2) for j in range(FATES)])
    template = np.stack([interp.reshape(2, FATES), observed_cont(source, cut)])

    def design(day, stamp, stay, p):
        a, h = day / 24., stamp / 24.
        base = np.array([a, h, stay, a * stay, h * stay, max(0., a + h - 1.), max(0., a - 1.)])
        return base if p is None else np.r_[base, p, p * stay]

    rows = []
    for age, record in zip(ages, curves):
        for i in (0, 1):
            for j, h in enumerate(HORIZONS):
                p = None if observed_state is None else source[CONTINUE][age]
                rows.append((design(age, h, i, p), record[i, j]))
    x, y = map(np.stack, zip(*rows))
    mu, nu = x.mean(axis=0), y.mean(axis=0)
    x -= mu
    beta = np.linalg.solve(x.T @ x + .2 * np.eye(x.shape[1]), x.T @ (y - nu))
    prediction = np.array([[nu + (design(cut, h, i, observed_state) - mu) @ beta for h in HORIZONS]
                           for i in (0, 1)])
    if origin is None:
        return normalize(template), normalize(prediction)
    offset = origin - source[CONTINUE][12]
    return normalize(template + offset), normalize(prediction + offset)


def observed_cont(source, age):
    return np.array([source[CONTINUE][age + h] for h in HORIZONS])


def scores(pred, truth, names=NAMES):
    verdict = {}
    base = truth[0] - truth[1]
    for name, z in pred.items():
        err = (z[0] - z[1]) - base
        metrics = {"branch_rmse": np.sqrt(np.mean(err**2, axis=1)).tolist(),
                   "fact_rmse": np.sqrt(np.mean((z - truth)**2, axis=-1)).tolist(),
                   "change_rmse": float(np.sqrt(np.mean((err[1] - err[0])**2))) if len(err) == 2 else None}
        decisions = {}
        for outcome in ("PN", "M"):
            j = names.index(outcome)
            choice = np.argmax(z[:, :, j], axis=0)
            chosen = truth[choice, np.arange(len(choice)), j]
            decisions[outcome] = (truth[:, :, j].max(axis=0) - chosen).tolist()
        metrics["observed_proportion_regret"] = decisions
        verdict[name] = metrics
    return verdict


def fold(source, held, cut, output):
    q, fitted = fit_q(training(source, cut), False)
    tempo, threshold, comparison = calibrate(q, source, cut)
    flows = {"base": Transfer(q), "clock": Transfer(q, tempo=tempo), "delay": Transfer(q, threshold=threshold)}
    p0 = held[CONTINUE][0]
    real = held[CONTINUE][cut]
    assert np.allclose(real, held[off_name(cut)][cut], atol=1e-12)
    truth = observed(held, cut)
    arrays = {"truth": truth, "p0": p0, "measured_cut": real, "Q": q,
              "tempo": tempo, "threshold": -1 if threshold is None else threshold, "cut_time": cut}
    result = {}
    predictions = {}
    for mode, flow in flows.items():
        guess = flow.push(p0, 0, cut, (72, 24, 999))
        other = 24 if cut == 12 else 12
        wrong = flow.push(p0, 0, other, (72, 24, 999))
        prefixes = {"open": guess, "skip": p0, "source": source[CONTINUE][cut], "measured": real, "swap_age": wrong}
        if cut > 12:
            prefixes["recent"] = flow.push(held[CONTINUE][12], 12, cut, (72, 24, 999))
            prefixes["recent_skip"] = held[CONTINUE][12]
        for variant, prefix in prefixes.items():
            key = f"{mode}_{variant}"
            predictions[key] = flow.branches(prefix, cut)
            arrays["cut_" + key] = prefix
            result[key] = float(np.sqrt(np.mean((prefix - real)**2)))
        if mode == "delay":
            predictions["delay_clear"] = flow.branches(guess, cut, clear=True)
    predictions["direct_template"], predictions["direct_ridge"] = baseline(source, cut)
    _, predictions["direct_measured"] = baseline(source, cut, real)
    if cut > 12:
        predictions["direct_recent"], _ = baseline(source, cut, origin=held[CONTINUE][12])
    predictions["zero"] = np.broadcast_to(observed_cont(source, cut), truth.shape)
    for pred in predictions.values():
        assert np.min(pred) >= -2e-12 and np.max(abs(pred.sum(-1) - 1)) < 2e-12
    np.savez_compressed(output, **arrays, **{"pred_" + k: v for k, v in predictions.items()})
    return {"metrics": scores(predictions, truth), "cut_error": result, "fit_objective": fitted,
            "ages_in_training": eligible_cuts(source, cut),
            "clock": tempo, "threshold": threshold, **comparison}


def pd_comparison(source, target, cut, source_fgf_off, out):
    q, loss = fit_q(training(source, held_age=-1, pd_age=cut), True)
    flow = Transfer(q)
    p3 = target[CONTINUE][24]
    # The independent sheet reports only PN, M, CE and UT. Starting from its
    # published D3, place recorded UT in the model's UT entry.
    p = np.zeros(FATES)
    p[[3, 4, 5, 6]] = p3
    suffix = ((cut, 24, cut), (cut, 24, 999))
    guess = flow.push(p, 24, cut, (72, 24, 999))
    pred = {}
    for name, state in (("open", guess), ("skip", p)):
        pred[name] = np.array([[flow.push(state, cut, cut + 24, x) @ PROJECTION] for x in suffix])
    pd_name = f"{off_name(cut)} PD {2+cut/24:g}-{3+cut/24:g}"
    truth = np.array([[target[k][cut + 24]] for k in (pd_name, off_name(cut))])
    pred["zero"] = np.broadcast_to(pred["open"][1], truth.shape)
    # Direct transfer of the closest available source PD contrast from the
    # same continuous-CHIR experiment, with an unblocked FGF-removal reference
    # at D3 if it survives the embargo (else the continued-FGF reference).
    alternatives = [a for a in (24, 36, 48) if a != cut]
    near = min(alternatives, key=lambda a: (abs(a - cut), a))
    selected = source[f"CH 2-5 FGF 0-{2+near/24:g}"][near+24] @ PROJECTION
    ref = source[source_fgf_off if near == 24 else "CH 2-5 FGF 0-5"][near+24] @ PROJECTION
    pred["direct_near"] = np.array([normalize(pred["open"][1] + (selected - ref)), pred["open"][1]])
    np.savez_compressed(out, p3=p, guess=guess, Q=q, truth=truth, cut_time=cut,
                        **{"pred_" + name: z for name, z in pred.items()})
    return {"metrics": scores(pred, truth, ("PN", "M", "CE", "UT")), "fit_objective": loss,
            "direct_nearest_source_age_hours": near}


def pulse_tests(source, target, out):
    q, loss = fit_q(training(source, held_age=-1), False)
    on_pre = q[CONDITIONS.index((1, 1, 0))]
    off_pre = q[CONDITIONS.index((0, 1, 0))]
    on = q[CONDITIONS.index((1, 0, 0))]
    off = q[CONDITIONS.index((0, 0, 0))]
    pulse = "CHIR 1 Pulse"
    double = "CHIR 2 Pulses"
    start = target[CONTINUE][12]
    for name in (pulse, double):
        assert np.max(abs(start - target[name][12])) < 2e-12
    assert np.max(abs(target[pulse][24] - target[double][24])) < 2e-12
    pulsed = start.copy()
    for law in (off_pre, on_pre, off_pre, on_pre):
        pulsed = pulsed @ expm(.125 * law)
    continuous = start @ expm(.5 * on_pre)
    averaged = start @ expm(.25 * (off_pre + on_pre))
    states = {
        "open": np.stack([pulsed, continuous]),
        "dose_only": np.stack([averaged, continuous]),
        "swap": np.stack([continuous, pulsed]),
        "measured": np.stack([target[pulse][24], target[CONTINUE][24]]),
        "zero": np.stack([continuous, continuous]),
    }
    history = {k: np.stack([z @ expm((h / 24) * on) for h in HORIZONS], axis=1)
               for k, z in states.items()}
    truth_history = np.array([[target[n][24 + h] for h in HORIZONS] for n in (pulse, CONTINUE)])
    intermittent = {}
    for name, common in (("open", pulsed), ("skip", start), ("measured", target[pulse][24])):
        intermittent[name] = np.array([[common @ expm(.125 * off) @ expm((h - 3) * on / 24) for h in HORIZONS],
                                       [common @ expm(h * on / 24) for h in HORIZONS]])
    base = intermittent["open"][1]
    initial_diff = pulsed @ (expm(.125 * off) - expm(.125 * on))
    intermittent["persist_3h_difference"] = np.stack([normalize(base + initial_diff), base])
    intermittent["zero"] = np.stack([base, base])
    truth_pulse = np.array([[target[n][24 + h] for h in HORIZONS] for n in (double, pulse)])
    np.savez_compressed(out, Q=q, start=start, pulse_cut=pulsed, continuous_cut=continuous,
                        measured_cut=target[pulse][24], truth_history=truth_history, truth_pulse=truth_pulse,
                        **{"history_" + k: v for k, v in history.items()},
                        **{"pulse_" + k: v for k, v in intermittent.items()})
    return {"fit_objective": loss, "same_age_history": scores(history, truth_history),
            "held_order": scores(intermittent, truth_pulse),
            "prefix_RMSE": np.sqrt(np.mean((states["open"] - states["measured"])**2, axis=-1)).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("xlsx", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--author-readout", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    assert hashlib.sha256(args.xlsx.read_bytes()).hexdigest() == SHA
    workbook = load_workbook(args.xlsx, read_only=True, data_only=True)
    initial, external = (table(workbook[name], args.author_readout) for name in SHEETS)
    result = {"xlsx_sha256": SHA, "author_readout": args.author_readout, "branch": {}, "second_action": {}}
    for source, target, name in ((initial, external, "test"), (external, initial, "initial")):
        for cut in eligible_cuts(target, None):
            key = f"{name}_{cut}"
            result["branch"][key] = fold(source, target, cut, args.output / f"{key}.npz")
    pd = table(workbook[PREDICTION_D], True)
    for age in (24, 36):
        key = f"pd_{age}"
        result["second_action"][key] = pd_comparison(initial, pd, age, CONTINUE, args.output / f"{key}.npz")
    result["pulse"] = pulse_tests(initial, external, args.output / "pulse.npz")
    (args.output / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
