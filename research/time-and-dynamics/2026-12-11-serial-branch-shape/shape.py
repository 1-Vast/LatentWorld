"""Replay a single cached predecision state across measured serial-dose horizons."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from serial_flow import convolution, cut_indices, direct_features, evolve, flow_features, load


H = np.array([12., 24., 36., 48., 60., 72., 96., 120.])
A = 3
VARIANTS = ("memoryless", "linear", "mode", "feedback")


def position(c, action):
    p, k, _ = cut_indices(c, action, H[A])
    i = abs(c.time[:, None]-(action+H[None, :])).argmin(axis=0)
    assert (i > k).all() and (np.diff(i) > 0).all()
    assert (abs(c.time[i]-action-H) <= 2.5).all()
    return p, k, i


def state_update(c, path, idx, variant, rates, coef, lines):
    p, k, _ = idx
    start, end = c.time[[p, k]]
    assert not any(max(start, left) < min(end, right) for left, right in c.pulse)
    gap = end-start
    previous = flow_features(c, [gap], path[1:]-path[:1], variant, lines)[0] @ coef
    n = 6 if variant == "feedback" else 5
    eff = coef[4] + coef[n*(1+lines.index(c.line))+4]
    denom = eff*rates[1]*np.expm1(gap/rates[1])/24.
    updated = path[1].copy()
    if abs(denom) > 1e-7:
        updated[3] = np.clip(updated[3]+.5*(c.count[k]-c.count[p]-previous)/denom, 0., c.dose)
    return updated


def flow_prediction(prefix, plans, idx, models, lines, paired, tag):
    p, k, i = idx
    now, later = prefix.time[k], prefix.time[i]
    outputs = {}
    cached = {}
    for variant in VARIANTS:
        params = models[variant]
        rates = params["config"]
        cf = np.asarray(paired.get(variant, params["coef"]))
        path = evolve(prefix, prefix.time[[p, k]], rates)
        versions = {variant: path[1]}
        if variant != "memoryless":
            skip = path[1].copy()
            skip[3] = 0.
            versions[variant+"_skip"] = skip
            if not paired or variant == "linear":
                versions[variant+"_updated"] = state_update(prefix, path, idx, variant, rates, cf, lines)
        for method, z in versions.items():
            cached[f"{tag}_{method}"] = z.copy()
            vals = []
            for plan in plans:
                end = evolve(plan, later, rates, start=now, state=z)
                vals.append(flow_features(prefix, later-now, end-z, variant, lines) @ cf)
                if method == variant:
                    np.testing.assert_allclose(end, evolve(plan, later, rates), atol=1e-10, rtol=0.)
            outputs[f"{tag}_{method}"] = np.array(vals)
    return outputs, cached


def direct_prediction(prefix, plans, idx, models, lines, paired):
    p, k, i = idx
    t, y = prefix.time, prefix.count
    out = {}
    for tag, coefficients in (("factual", {}), ("paired", paired)):
        method = "direct_open"
        settings = models[method]
        coef = np.asarray(coefficients.get(method, settings["coef"]))
        conf = settings["config"]
        common = direct_features(prefix, [t[k]], t[prefix.origin], y[prefix.origin], prefix.growth, lines, conf)
        out[tag+"_direct"] = np.array([
            (direct_features(arm, t[i], t[prefix.origin], y[prefix.origin], prefix.growth, lines, conf)-common) @ coef
            for arm in plans])
    settings = models["direct_update"]
    recent_growth = (y[k]-y[p])/((t[k]-t[p])/24.)
    out["direct_updated"] = np.array([
        direct_features(arm, t[i], t[k], y[k], recent_growth, lines, settings["config"]) @ settings["coef"]
        for arm in plans])
    return out


def anchor_direct(known, action, timestamps, plans):
    delta = known[1, A]-known[0, A]
    time = (timestamps-action)/(timestamps[A]-action)
    phases = [convolution(arm, timestamps, 24.)[:, 0] for arm in plans]
    extra = phases[1]-phases[0]
    assert extra[A] > 0. and (extra >= 0.).all()
    scales = {"time_linear": time, "time_capped": time.clip(0., 1.), "exposure_capped": extra/extra[A],
              "anchor_constant": np.ones(len(H))}
    return {"anchor_"+method: np.stack([known[0], known[0]+relative*delta])
            for method, relative in scales.items()}


def summarize(rows, physical_time, action, withdrawal):
    n = len(rows)
    arms = np.array([r["actual_arm"] for r in rows], dtype=int)
    truth = np.array([r["truth"] for r in rows])
    groups = [truth[arms == k] for k in (0, 1)]
    branches = groups[1].mean(0)-groups[0].mean(0)
    halves = [groups[1][i::2].mean(0)-groups[0][i::2].mean(0) for i in range(2)]
    scores = {}
    for method in rows[0]["prediction"]:
        pp = np.array([r["prediction"][method] for r in rows])
        branch = (pp[:, 1]-pp[:, 0]).mean(0)
        diff = branch-branches
        err = truth-pp[np.arange(n), arms]
        mae = [np.mean(err[arms == a]**2, axis=0) for a in (0, 1)]
        regret = np.where(branch*branches < 0, abs(branches), np.where(branch == 0, abs(branches)/2., 0.))
        scores[method] = dict(branch=branch.tolist(), abs_branch_error=abs(diff).tolist(),
                              anchored_shape_error=abs(diff-diff[A]).tolist(),
                              factual_rmse=np.sqrt(np.mean(mae, axis=0)).tolist(), regret=regret.tolist())
    return dict(h=H.tolist(), elapsed_h=(physical_time-action).tolist(), endpoint_age=physical_time.tolist(),
                post_withdrawal_h=(physical_time-withdrawal).tolist(), truth_branch=branches.tolist(),
                technical_halves=np.array(halves).tolist(), scores=scores,
                well_count=[int((arms == g).sum()) for g in (0, 1)])


def evaluate(cultures, menus, models, lines, paired):
    all_rows, scored = [], []
    for menu in menus:
        plate = menu["plate"]
        decision = menu["cut_h"]
        groups = [menu["stop_pulses"], menu["redose_pulses"]]
        selected = sorted([c for c in cultures if c.plate == plate and len(c.pulse) in groups], key=lambda c: c.well)
        assert set(c.split for c in selected) == {"test"}
        assert len(selected) == 2*menu["n_each_arm"] == 24
        canonical = next(c for c in selected if len(c.pulse) == groups[1])
        np.testing.assert_allclose(canonical.pulse[-1][0], decision, atol=1e-6, rtol=0.)
        rows = []
        reference = None
        for c in selected:
            arm = groups.index(len(c.pulse))
            assert c.dose == canonical.dose
            np.testing.assert_allclose(c.pulse, canonical.pulse[:groups[arm]], atol=1e-6, rtol=0.)
            plans = [replace(c, pulse=canonical.pulse[:a]) for a in groups]
            idx = position(c, decision)
            _, k, ii = idx
            elapsed = c.time[ii]
            if reference is None:
                reference = np.r_[c.time[k], elapsed]
            else:
                np.testing.assert_array_equal(reference, np.r_[c.time[k], elapsed])
            factual, cached_factual = flow_prediction(plans[0], plans, idx, models, lines, {}, "factual")
            frozen, cached_paired = flow_prediction(plans[0], plans, idx, models, lines, paired, "paired")
            direct = direct_prediction(plans[0], plans, idx, models, lines, paired)
            shapes = anchor_direct(frozen["paired_linear"], decision, elapsed, plans)
            for a, v in shapes.items():
                np.testing.assert_allclose(v[:, A], frozen["paired_linear"][:, A], atol=1e-10, rtol=0.)
            for tag, m in (("factual", factual), ("paired", frozen)):
                np.testing.assert_allclose(np.diff(m[tag+"_linear"], axis=0),
                                           np.diff(m[tag+"_linear_skip"], axis=0), atol=1e-10, rtol=0.)
            null = np.broadcast_to(frozen["paired_linear"][0], (2, len(H)))
            pred = factual | frozen | direct | shapes | {"zero_branch": null}
            rows.append(dict(well=c.well, plate=c.plate, decision=decision, cut_image=c.time[k], endpoint=elapsed.tolist(),
                             actual_arm=arm, truth=(c.count[ii]-c.count[k]).tolist(),
                             state={m: v.tolist() for m, v in (cached_factual | cached_paired).items()},
                             prediction={m: v.tolist() for m, v in pred.items()}))
        result = summarize(rows, reference[1:], decision, canonical.pulse[-1][1])
        result.update(menu)
        scored.append(result)
        all_rows.extend(rows)
    return all_rows, scored


def aggregate(scored):
    plates = sorted({s["plate"] for s in scored})
    grouped = [[s for s in scored if s["plate"] == p] for p in plates]
    result = {}
    temporal_masks = {"off_anchor": H != 48., "early": H < 48., "late": H > 48.,
                      "through_72": (H <= 72.) & (H != 48.)}
    for method in scored[0]["scores"]:
        data = {}
        for met in ("abs_branch_error", "anchored_shape_error", "factual_rmse", "regret"):
            values = np.array([np.mean([s["scores"][method][met] for s in g], axis=0) for g in grouped])
            overall = values.mean(0)
            data[met] = {"by_h": overall.tolist(), "by_plate": dict(zip(plates, values.tolist())),
                         **{n: float(np.mean(overall[v])) for n, v in temporal_masks.items()}}
        double_actual, double_predicted, centered = [], [], []
        for g in grouped:
            early, late = sorted(g, key=lambda g: g["cut_h"])
            t = np.array(late["truth_branch"])-np.array(early["truth_branch"])
            p = np.array(late["scores"][method]["branch"])-np.array(early["scores"][method]["branch"])
            double_actual.append(t)
            double_predicted.append(p)
            centered.append(np.abs(p-t))
        dd = np.mean(centered, axis=0)
        data["deep_history_double_error"] = {"by_h": dd.tolist(), "off_anchor": float(np.mean(dd[H!=48.])),
                                             "actual_by_plate": np.asarray(double_actual).tolist(),
                                             "predicted_by_plate": np.asarray(double_predicted).tolist()}
        result[method] = data
    return result


def run(source, out):
    manifest = json.loads((source/"panels/manifest.json").read_text(encoding="utf-8"))
    factual = json.loads((source/"runs/frozen/summary.json").read_text(encoding="utf-8"))
    trained = json.loads((source/"runs/branch/summary.json").read_text(encoding="utf-8"))
    paired = {m: val["coefficients"] for m, val in trained["fits"].items()}
    cultures = load(source/"panels/howard_trajectories.npz")
    rows, scored = evaluate(cultures, manifest["menus"], factual["models"], factual["lines"], paired)
    def equal_anchor(prior, tag, matches):
        for i, s in enumerate(scored):
            for now, then in matches.items():
                new = s["scores"][now]
                old = prior["menus"][i]["scores"][then]
                for metric in ("branch", "abs_branch_error", "factual_rmse", "regret"):
                    np.testing.assert_allclose(new[metric][A], old[metric], atol=1e-10, rtol=0.,
                                               err_msg=f"{tag} {i} {metric} {now}")
    for prior, tag in ((factual, "factual"), (trained, "paired")):
        archived = {tag+"_"+v: v for v in VARIANTS}
        archived[tag+"_direct"] = "direct_open"
        equal_anchor(prior, tag, archived)
    out.mkdir(parents=True, exist_ok=True)
    (out/"predictions.json").write_text(json.dumps(rows, allow_nan=False)+"\n", encoding="utf-8")
    note = "Archived-shallow-fit, entire-deep-plate tests, retrospective beyond the originally scored anchor."
    summary = dict(note=note, horizons=H.tolist(), n_menus=len(scored), n_plates=len({g["plate"] for g in scored}),
                   physical_wells=len({(r["plate"], r["well"]) for r in rows}), anchor_verified=True,
                   menus=scored, aggregate=aggregate(scored))
    (out/"scores.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    run(*(Path(a) for a in sys.argv[1:]))
