"""Frozen 15 h ERK dynamics with an origin anchor, tested on dose and timing transfer."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import experiment as base


EVENT, START, TRAIN_CUT, LATE_CUT, END, STRIDE = 29, 49, 149, 169, 189, 5
TIMES = np.arange(START, END, STRIDE)
PENALTY = 0.01


def load(path, cut):
    args = SimpleNamespace(event=EVENT, start=START, cut=cut, horizon=END-1, stride=STRIDE)
    with np.load(path, allow_pickle=False) as panel:
        data, _ = base.prepare(panel, args)
        if "source_row" in panel:
            data["source_row"] = panel["source_row"][data["source_index"]]
    return data


def inputs(state, arm, t, cut, origin, anchored, erase=False):
    active = arm * (t >= cut)
    age = (t - EVENT) / (END - EVENT)
    since = max(0, t - cut) / (END - TRAIN_CUT)
    cols = [base.features(state, active), np.full(len(arm), age), np.full(len(arm), age*age), active * since]
    if anchored:
        gap = np.zeros(len(arm)) if erase else origin - state[:, 0]
        cols.extend([gap, active * gap])
    return np.column_stack(cols)


def integrate(model, state, arm, times, cut, origin, anchored, erase=False):
    path = []
    for t in times:
        x = inputs(state, arm, t, cut, origin, anchored, erase)
        next_level = state[:, 0] + base.evaluate(model, x)[:, 0]
        state = np.column_stack((next_level, state[:, :2]))
        path.append(next_level)
    return np.column_stack(path), state


def train(data, ids, tag, saved):
    b, arm = data["blocks"][ids], data["treated"][ids]
    origin = b[:, 2]
    current = [b[:, j:j+3][:, ::-1] for j in range(len(TIMES))]
    delta = np.concatenate([b[:, 3+j] - s[:, 0] for j, s in enumerate(current)])[:, None]
    weights = np.tile(base.weights_for(data, ids), len(TIMES))
    models = {}
    for key in ("shared", "anchor"):
        x = np.vstack([inputs(s, arm, t, TRAIN_CUT, origin, key == "anchor") for t, s in zip(TIMES, current)])
        models[key] = base.fit(x, delta, weights, PENALTY)
        base.record(saved, tag + "_" + key, models[key])
    # Separate arm-specific direct readouts, with all 28 time targets in each.
    for label, bit in (("g0", 0), ("g1", 1)):
        select = arm == bit
        weighted = base.weights_for(data, ids[select])
        models[label] = base.fit(base.shape(current[0][select]), b[select, 3:] - origin[select, None],
                                 weighted, PENALTY)
        base.record(saved, tag + "_" + label, models[label])
    return models


def predict(models, data, ids, cut):
    blocks = data["blocks"][ids]
    start = blocks[:, :3][:, ::-1]
    origin = start[:, 0]
    k = (cut - START) // STRIDE
    true_mid = blocks[:, k:k+3][:, ::-1]
    factual = data["treated"][ids]
    # Permutations are computed within a single held date, plate and well.
    units = np.column_stack((data["plate"][ids], data["well"][ids]))
    donor = np.full(len(ids), -1, dtype=int)
    for group in np.unique(units, axis=0):
        i = np.flatnonzero((units == group).all(axis=1))
        if len(i) > 1:
            donor[i] = np.roll(i, 1)
    donor_origin = np.where(donor >= 0, origin[donor], np.nan)
    out = dict(start_state=start, observed_mid=true_mid, truth=blocks[:, 3+k:], truth_prefix=blocks[:, 3:3+k],
               donor_source_index=np.where(donor >= 0, data["source_index"][ids[donor]], -1))
    zeros, ones = np.zeros(len(ids)), np.ones(len(ids))
    for key in ("shared", "anchor"):
        anchored = key == "anchor"
        model = models[key]
        def run(s, actions, times, original=origin, erase=False):
            return integrate(model, s, actions, times, cut, original, anchored, erase)
        prefix, mid = run(start, zeros, TIMES[:k])
        alternate_prefix, alternate_mid = run(start, ones, TIMES[:k])
        np.testing.assert_array_equal(prefix, alternate_prefix)
        np.testing.assert_array_equal(mid, alternate_mid)
        out[key + "_prefix"], out[key + "_mid"] = prefix, mid
        out[key + "_if_continue"] = run(mid, zeros, TIMES[k:])[0]
        out[key + "_if_inhibit"] = run(mid, ones, TIMES[k:])[0]
        out[key] = np.where(factual[:, None] == 1, out[key + "_if_inhibit"], out[key + "_if_continue"])
        swapped = start + (mid[donor] - start[donor])
        swapped[donor < 0] = np.nan
        out[key + "_swap_mid"], out[key + "_restart"] = run(swapped, factual, TIMES[k:])[0], run(true_mid, factual, TIMES[k:])[0]
        out[key + "_skip_mid"] = run(start, factual, TIMES[k:])[0]
        if anchored:
            # Erasure sets both additional columns to zero at every step. The original
            # measured starting three-vector is identical to the main model in each arm.
            for name, alt, erase in (("erase_anchor", origin, True), ("swap_anchor", donor_origin, False)):
                _, alt_mid = run(start, zeros, TIMES[:k], alt, erase)
                out[name] = run(alt_mid, factual, TIMES[k:], alt, erase)[0]
    curve0 = origin[:, None] + base.evaluate(models["g0"], base.shape(start))
    curve1 = origin[:, None] + base.evaluate(models["g1"], base.shape(start))
    k0 = (TRAIN_CUT - START) // STRIDE
    n = len(TIMES) - k
    out["direct_if_continue"] = curve0[:, k:]
    if cut == TRAIN_CUT:
        out["direct_if_inhibit"] = curve1[:, k:]
    else:
        out["direct_if_inhibit"] = curve0[:, k:] + (curve1[:, k0:k0+n] - curve0[:, k0:k0+n])
    out["direct"] = np.where(factual[:, None] == 1, out["direct_if_inhibit"], out["direct_if_continue"])
    return out


def dispersion(pred, truth):
    vx, vy = float(np.var(pred)), float(np.var(truth))
    ratio = vx / vy if vy > 0 else None
    corr = float(np.mean((pred-pred.mean()) * (truth-truth.mean())) / np.sqrt(vx*vy)) if min(vx, vy) > 0 else None
    return {"predicted_variance": vx, "observed_variance": vy, "ratio": ratio, "correlation": corr}


def summarize(data, test, p):
    meta = np.column_stack([data[k][test] for k in ("date", "plate", "well", "arm")])
    checks, arms = [], {}
    methods = ("shared", "anchor", "direct", "shared_swap_mid", "shared_skip_mid", "shared_restart",
               "anchor_swap_mid", "anchor_skip_mid", "anchor_restart", "erase_anchor", "swap_anchor")
    for day, plate, well, arm in np.unique(meta, axis=0):
        w = (meta == [day, plate, well, arm]).all(axis=1)
        item = dict(date=day, plate=plate, well=well, arm=arm, cells=int(w.sum()))
        for key in ("shared", "anchor"):
            y, obs, src = p[key + "_mid"][w, 0], p["observed_mid"][w, 0], p["start_state"][w, 0]
            item[key] = {"level": dispersion(y, obs), "change": dispersion(y-src, obs-src)}
        checks.append(item)
    for day, arm in np.unique(meta[:, [0, 3]], axis=0):
        i = np.flatnonzero((meta[:, 0] == day) & (meta[:, 3] == arm))
        w = base.weights_for(data, test[i])
        truth = p["truth"][i]
        entry = {"truth_mean": (w @ truth).tolist(), "methods": {}}
        for key in methods:
            pred = p[key][i]
            if not np.isfinite(pred).all():
                continue
            mse = w @ ((pred - truth)**2)
            entry["methods"][key] = dict(mse=float(mse.mean()), final_mse=float(mse[-1]),
                                        trajectory_mse=mse.tolist(), prediction_mean=(w @ pred).tolist())
        arms.setdefault(str(arm), {})[str(day)] = entry
    macro = {}
    for arm, days in arms.items():
        macro[arm] = {key: float(np.mean([d["methods"][key]["mse"] for d in days.values()]))
                      for key in methods if all(key in d["methods"] for d in days.values())}
    contrasts = {}
    for key in ("shared", "anchor"):
        queries = {f"{target}_if_{arm}": p[f"{source}_if_{arm}"]
                   for target, source in (("open", key), ("direct", "direct"))
                   for arm in ("continue", "inhibit")}
        contrasts[key] = base.branch_contrasts(data, queries, p["truth"], test)
    return {"by_arm_date": arms, "arm_macro_mse": macro, "cut_within_well": checks,
            "branch_contrast": contrasts, "exact_prefix_invariance_cells": len(test)}


def main(args):
    inputs_by_panel = {"dose10_15h": (args.train, TRAIN_CUT), "dose1_15h": (args.transfer, TRAIN_CUT),
                       "dose10_17h": (args.late10, LATE_CUT), "dose1_17h": (args.late1, LATE_CUT)}
    primary = load(args.train, TRAIN_CUT)
    models, saved = {}, {}
    dates = np.unique(primary["date"])
    if len(dates) < 2:
        raise ValueError("Multiple dates are required for training without the evaluation date")
    for j, day in enumerate(dates):
        tr = np.flatnonzero(primary["date"] != day)
        if len(np.unique(primary["arm"][tr])) != 2:
            raise ValueError(f"Training for held date {day} is missing an arm")
        models[day] = train(primary, tr, f"f{j}", saved)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out / "weights.npz", **saved)
    manifest = {"weight_folds": {f"f{j}": str(day) for j, day in enumerate(dates)}, "panels": {},
                "frames": dict(event=EVENT, start=START, train_cut=TRAIN_CUT, late_cut=LATE_CUT,
                               inclusive_end=END-1, step=STRIDE, fixed_age_denominator=END-EVENT,
                               fixed_drug_age_denominator=END-TRAIN_CUT), "ridge": PENALTY}
    origins = {}
    for label, (path, cut) in inputs_by_panel.items():
        data = primary if label == "dose10_15h" else load(path, cut)
        if set(data["date"]) != set(dates):
            raise ValueError(f"Acquisition dates differ in {label}; a frozen matching fold is required")
        outputs, groups = {}, []
        for day in dates:
            ids = np.flatnonzero(data["date"] == day)
            if len(np.unique(data["arm"][ids])) != 2:
                raise ValueError(f"Both treatment arms are required on {day} in {label}")
            groups.append(ids)
            for key, value in predict(models[day], data, ids, cut).items():
                outputs.setdefault(key, []).append(value)
        test = np.concatenate(groups)
        pred = {k: np.concatenate(v) for k, v in outputs.items()}
        summary = summarize(data, test, pred)
        dest = args.out / label
        dest.mkdir(exist_ok=True)
        ids = {k: data[k][test] for k in ("date", "plate", "well", "arm", "source_index")}
        if "source_row" in data:
            ids["source_row"] = data["source_row"][test]
            origins[label] = {a: set(ids["source_row"][ids["arm"] == a]) for a in ("continue", "inhibit")}
        np.savez_compressed(dest / "predictions.npz", **ids, **pred)
        (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        manifest["panels"][label] = dict(cells=len(test), dates=len(dates), cut=cut)
    manifest["early_late_overlap"] = {
        dose: {a: len(origins[f"{dose}_15h"][a] & origins[f"{dose}_17h"][a]) for a in ("continue", "inhibit")}
        for dose in ("dose1", "dose10") if f"{dose}_15h" in origins and f"{dose}_17h" in origins}
    (args.out / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("train", "transfer", "late10", "late1", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    main(parser.parse_args())
