"""Contract endpoint residuals around a date-cross-fitted conditional-mean teacher."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import flow


LAMBDAS = {"fm0": 0., "fm05": 0.5, "fm1": 1.}
PARAMS = ("mean", "scale", "bias", "coef")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def restore(weights, prefix, keys=PARAMS):
    return {k: weights[prefix + "_" + k] for k in keys}


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-9, atol=2e-9, equal_nan=True)
    finite = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.


def new_moments():
    return flow.Moments(3*flow.RANK+5, flow.RANK)


def train(data, ids, fold, reference, saved):
    enc = restore(reference, fold + "_rrr", ("axes", "xmean", "xscale"))
    reader = restore(reference, fold + "_rrr_reader")
    old_step = restore(reference, fold + "_rrr_step")
    old_fm = restore(reference, fold + "_rrr_fm")
    flow.store(saved, fold + "_rrr", enc)
    flow.store(saved, fold + "_reader", reader)
    saved[fold + "_train_source_row"] = data["source_row"][ids]
    z = flow.encode(enc, data["x"][ids])
    dose = np.log1p(data["dose"][ids]) / np.log(11)
    inhibit = (data["arm"][ids] == "inhibit").astype(float)
    dates = np.unique(data["date"][ids])
    if len(dates) != 2:
        raise ValueError("The frozen outer fold requires exactly two inner training dates")
    partitions, inner = [], {}
    for n, date in enumerate(dates):
        hold = data["date"][ids] == date
        w, _ = flow.strata(data, ids[~hold])
        moments = new_moments()
        for j, t in enumerate(flow.TIMES):
            x = flow.field_x(z[~hold, j], dose[~hold], inhibit[~hold] * (t >= flow.EARLY), t+2.5, flow.EARLY)
            moments.add(x, z[~hold, j+1] - z[~hold, j], w)
        teacher = moments.fit()
        partitions.append((hold, teacher))
        key = f"inner{n}"
        flow.store(saved, fold + "_" + key, teacher)
        saved[f"{fold}_{key}_train_source_row"] = data["source_row"][ids[~hold]]
        inner[key] = {"excluded_date": str(date), "training_dates": np.unique(data["date"][ids[~hold]]).tolist()}
    w, _ = flow.strata(data, ids)
    fm = {k: new_moments() for k in LAMBDAS}
    raw_step, distill = new_moments(), new_moments()
    for j, t in enumerate(flow.TIMES):
        initial, target = z[:, j], z[:, j+1]
        delta = target - initial
        active = inhibit * (t >= flow.EARLY)
        x = flow.field_x(initial, dose, active, t+2.5, flow.EARLY)
        teacher_delta = np.empty_like(delta)
        for hold, teacher in partitions:
            teacher_delta[hold] = flow.apply(teacher, x[hold])
        raw_step.add(x, delta, w)
        distill.add(x, teacher_delta, w)
        for name, shrink in LAMBDAS.items():
            selected = delta if shrink == 1 else teacher_delta + shrink * (delta - teacher_delta)
            for u, q in zip(flow.GL_NODES, flow.GL_WEIGHTS):
                field = flow.field_x(initial + u*selected, dose, active, t+5*u, flow.EARLY)
                fm[name].add(field, selected/flow.DT, w*q)
    models = {k: m.fit() for k, m in fm.items()}
    refit_step = raw_step.fit()
    matches = {"teacher": max(check(refit_step[k], old_step[k]) for k in PARAMS),
               "fm1": max(check(models["fm1"][k], old_fm[k]) for k in PARAMS)}
    models.update(teacher=old_step, distill=distill.fit())
    for name, model in models.items():
        flow.store(saved, fold + "_" + name, model)
    direct = {}
    for key in ("raw", "history"):
        direct[key] = {}
        for name in ("g0", "g1"):
            prefix = f"{fold}_direct_{key}_{name}"
            direct[key][name] = restore(reference, prefix)
            flow.store(saved, prefix, direct[key][name])
    return (enc, reader, models, direct), {"inner": inner, "max_abs_parameter_error": matches}


def predict(data, ids, fitted, dose_value, cut):
    enc, reader, models, direct = fitted
    k = (cut - flow.NODES[0]) // 5
    z0, obs = (flow.encode(enc, data["x"][ids, j]) for j in (0, k))
    donor = flow.donors(data, ids)
    factual = (data["arm"][ids] == "inhibit")[:, None]
    dose = float(np.log1p(dose_value)/np.log(11))
    pred = dict(truth=data["obs"][ids, 1:], initial_observed=data["obs"][ids, 0],
                rrr_start=z0, rrr_observed_mid=obs,
                swap_donor_source_row=np.where(donor >= 0, data["source_row"][ids[donor]], -1))
    for name, model in models.items():
        kind = "fm" if name in LAMBDAS else "step"
        curves = [flow.maps(model, kind, dose, active, cut, 4) for active in (False, True)]
        for first, second in zip(curves[0][:k], curves[1][:k]):
            for a, b in zip(first, second):
                np.testing.assert_array_equal(a, b)
        prefix, mid = flow.roll(z0, curves[0][:k], reader)
        pred[name + "_mid"] = mid
        swap = z0 + (mid[donor] - z0[donor])
        swap[donor < 0] = np.nan
        for variant, state in (("", mid), ("_swap", swap), ("_skip", z0), ("_restart", obs)):
            cont, inhib = [np.column_stack((prefix, flow.roll(state, m[k:], reader)[0])) for m in curves]
            pred[name + variant] = np.where(factual, inhib, cont)
            if not variant:
                pred[name + "_if_continue"] = cont
                pred[name + "_if_inhibit"] = inhib
    first = (flow.EARLY - flow.NODES[0]) // 5
    length = len(flow.TIMES) - k
    for name, heads in direct.items():
        x = data["raw"][ids] if name == "raw" else data["x"][ids, 0]
        dx = flow.dx(x, np.full(len(ids), dose))
        g0, g1 = flow.apply(heads["g0"], dx), flow.apply(heads["g1"], dx)
        treated = g0.copy()
        if cut == flow.EARLY:
            treated[:, k:] = g1[:, k:]
        else:
            treated[:, k:] += g1[:, first:first+length] - g0[:, first:first+length]
        key = "direct_" + name
        pred[key] = np.where(factual, treated, g0)
        pred[key + "_if_continue"] = g0
        pred[key + "_if_inhibit"] = treated
    return pred


def existing_identity(reference, label, output):
    errs = {}
    with np.load(reference / label / "predictions.npz", allow_pickle=False) as old:
        for key in ("source_row", "arm", "date", "plate", "well", "cut", "original_cut", "swap_donor_source_row"):
            np.testing.assert_array_equal(old[key], output[key])
        for key in ("truth", "rrr_start", "rrr_observed_mid"):
            errs[key] = check(old[key], output[key])
        for key, baseline in (("teacher", "rrr_step"), ("fm1", "rrr_fm")):
            for suffix in ("", "_if_continue", "_if_inhibit", "_skip", "_swap", "_restart", "_mid"):
                errs[key+suffix] = check(old[baseline+suffix], output[key+suffix])
        for key in ("direct_raw", "direct_history"):
            for suffix in ("", "_if_continue", "_if_inhibit"):
                errs[key+suffix] = check(old[key+suffix], output[key+suffix])
    return errs


def run_panel(data, models, label, dose, cut, outdir, reference=None):
    keep = np.isclose(data["dose"], dose, rtol=0, atol=1e-7) & (
        (data["arm"] == "continue") | ((data["arm"] == "inhibit") & (data["cut"] == cut)))
    if set(np.unique(data["date"][keep])) != set(models):
        raise ValueError(f"Date coverage for {label} differs from the frozen models")
    pieces, groups = {}, []
    for day, fit in models.items():
        ids = np.flatnonzero(keep & (data["date"] == day))
        if set(data["arm"][ids]) != {"continue", "inhibit"}:
            raise ValueError(f"Incomplete arm coverage for {label} on {day}")
        groups.append(ids)
        for key, values in predict(data, ids, fit, dose, cut).items():
            pieces.setdefault(key, []).append(values)
    ids = np.concatenate(groups)
    order = np.argsort(ids, kind="stable")
    ids = ids[order]
    output = {k: np.concatenate(v)[order] for k, v in pieces.items()}
    output.update({k: data[k][ids] for k in ("source_row","date","plate","well","arm","dose")})
    output.update(cut=np.full(len(ids), cut), original_cut=data["cut"][ids])
    matches = existing_identity(reference, label, output) if reference else {}
    dest = outdir / label
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "predictions.npz", **output)
    return {"cut": int(cut), "rows": len(ids), "dates": np.unique(output["date"]).tolist(),
            "max_abs_parent_prediction_error": matches}


def main(args):
    parent = json.loads((args.reference / "manifest.json").read_text(encoding="utf-8"))
    if digest(args.panel) != parent["input_sha256"]:
        raise ValueError("Original panel does not match the training manifest")
    data, _ = flow.load(args.panel)
    saved, fits = {}, {}
    details = {"folds": {}, "groups": {}, "lambdas": LAMBDAS, "input_sha256": parent["input_sha256"],
               "parent_weights_sha256": digest(args.reference / "weights.npz")}
    with np.load(args.reference / "weights.npz", allow_pickle=False) as reference:
        for fold, f in parent["folds"].items():
            source = reference[fold + "_train_source_row"]
            ids = np.flatnonzero(np.isin(data["source_row"], source))
            np.testing.assert_array_equal(data["source_row"][ids], source)
            day = f["held_date"]
            if day in data["date"][ids]:
                raise ValueError("Held date appears in outer training source rows")
            fits[day], result = train(data, ids, fold, reference, saved)
            details["folds"][fold] = dict(result, held_date=day)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "weights.npz", **saved)
    for label, group in parent["groups"].items():
        if label == "natural":
            continue
        dose = float(label.split("_")[0].removeprefix("dose"))
        details["groups"][label] = run_panel(data, fits, label, dose, group["cut"], args.out, args.reference)
    extra, excluded = flow.load(args.extra)
    new = np.isclose(extra["dose"], 0.3164, rtol=0, atol=1e-7) & (
        (extra["arm"] == "continue") | ((extra["arm"] == "inhibit") & (extra["cut"] == flow.LATE)))
    overlap = np.intersect1d(data["source_row"], extra["source_row"][new])
    if len(overlap):
        raise ValueError("New-dose source rows overlap the original complete panel")
    label = "dose0.3164_18h"
    details["groups"][label] = run_panel(extra, fits, label, 0.3164, flow.LATE, args.out)
    details.update(extra_sha256=digest(args.extra), extra_incomplete_cells_excluded=excluded,
                   extra_rows_seen_in_parent=len(overlap), weight_keys=sorted(saved),
                   teacher_cross_fit="Outer RRR coordinates fixed; inner date excluded from its transition teacher")
    (args.out / "manifest.json").write_text(json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("panel", "extra", "reference", "out"):
        p.add_argument("--" + arg, required=True, type=Path)
    main(p.parse_args())
