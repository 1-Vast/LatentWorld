"""Calibrate uncertainty of frozen latent means and assimilate one EKAR reading."""
import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

import flow
import shrink


CUTS = (149, 169, 179)
NORMAL = NormalDist()
Z80 = NORMAL.inv_cdf(0.9)
M = 64
QUANTILES = np.array([NORMAL.inv_cdf((i + .5) / M) for i in range(M)])
BOUND = (2 * sum(NORMAL.pdf(q) for q in QUANTILES)
         - 2 * sum(NORMAL.pdf(NORMAL.inv_cdf(i/M)) for i in range(1, M)))
BASES = ("fm05", "fm05_noacc", "teacher", "teacher_noacc", "direct_raw")
METHODS = [s + suffix for s in BASES for suffix in ("", "_update")]


def centered(x, w):
    return x - w @ x


def latent_calibration(data, ids, enc, reader, model, kind):
    z = flow.encode(enc, data["x"][ids])
    err = np.empty_like(z[:, 1:])
    arms, doses = data["arm"][ids], data["dose"][ids]
    categories = np.where((arms == "natural")[:, None], 0,
                          np.where((arms == "inhibit")[:, None] & (flow.TIMES >= flow.EARLY), 2, 1))
    for dose in np.unique(doses):
        for arm in np.unique(arms[doses == dose]):
            i = np.flatnonzero((arms == arm) & (doses == dose))
            maps = flow.maps(model, kind, np.log1p(dose)/np.log(11), arm == "inhibit", flow.EARLY, 4)
            for j, (a, b) in enumerate(maps):
                err[i, j] = z[i, j+1] - (z[i, j] @ a + b)
    means, qs = [], []
    for cat in (0, 1, 2):
        counts = (categories == cat).sum(axis=1)
        i = np.flatnonzero(counts > 0)
        w, _ = flow.strata(data, ids[i])
        cells, steps = np.nonzero(categories[i] == cat)
        mass = w[cells] / counts[i[cells]]
        errors = err[i[cells], steps]
        mu = mass @ errors
        means.append(mu)
        qs.append((errors-mu).T @ (mass[:, None] * (errors-mu)))
    w, _ = flow.strata(data, ids)
    er = data["obs"][ids] - flow.apply(reader, z)[:, :, 0]
    bias = w @ er.mean(axis=1)
    r = float(w @ ((er-bias)**2).mean(axis=1))
    return np.stack(qs), np.stack(means), r


def direct_curves(heads, data, ids):
    x = flow.dx(data["raw"][ids], np.log1p(data["dose"][ids]) / np.log(11))
    return flow.apply(heads["g0"], x), flow.apply(heads["g1"], x)


def slope_stats(target, innovation, w):
    e = centered(target, w)
    u = centered(innovation[:, None], w)[:, 0]
    v = float(w @ (u*u))
    cov = (w*u) @ e
    slope = cov / v if v > 0 else np.zeros_like(cov)
    return slope, w @ (e*e), cov, v


def calibrate_direct(data, ids, heads):
    g0, g1 = direct_curves(heads, data, ids)
    b = data["obs"][ids, 1:]
    cont, drug = [np.flatnonzero(data["arm"][ids] == arm) for arm in ("continue", "inhibit")]
    wc, _ = flow.strata(data, ids[cont])
    wi, _ = flow.strata(data, ids[drug])
    rc = b[cont] - g0[cont]
    k0 = (flow.EARLY-flow.NODES[0])//5
    pre_drug = b[drug, k0-1] - g0[drug, k0-1]
    beta_i, vi, ci, ui = slope_stats(b[drug, k0:] - g1[drug, k0:], pre_drug, wi)
    beta_early = slope_stats(rc, rc[:, k0-1], wc)[0]
    result = {}
    for cut in CUTS:
        k = (cut-flow.NODES[0])//5
        beta0, v0, c0, u0 = slope_stats(rc, rc[:, k-1], wc)
        n = len(flow.TIMES) - k
        # Match absolute time for background and elapsed drug time for the added effect.
        beta1 = beta0[k:] + beta_i[:n] - beta_early[k0:k0+n]
        v0u = v0[k:] - 2*beta0[k:]*c0[k:] + beta0[k:]**2*u0
        v1u = vi[:n] - 2*beta1*ci[:n] + beta1**2*ui
        result[cut] = dict(v0=v0, v1=np.r_[v0[:k], vi[:n]], beta0=beta0[k:], beta1=beta1,
                           updated_v0=np.r_[v0[:k], np.maximum(v0u, 0)],
                           updated_v1=np.r_[v0[:k], np.maximum(v1u, 0)])
    return result


def calibrate(data, reference, fold, day, weights):
    source = reference[fold + "_train_source_row"]
    ids = np.flatnonzero(np.isin(data["source_row"], source))
    np.testing.assert_array_equal(data["source_row"][ids], source)
    assert day not in data["date"][ids]
    enc = shrink.restore(reference, fold + "_rrr", ("axes", "xmean", "xscale"))
    reader = shrink.restore(reference, fold + "_reader")
    models = {m: shrink.restore(reference, fold + "_" + m) for m in ("fm05", "teacher")}
    heads = {k: shrink.restore(reference, fold + "_direct_raw_" + k) for k in ("g0", "g1")}
    qs, rs = {}, []
    for key, model in models.items():
        q, mean, r = latent_calibration(data, ids, enc, reader, model, "fm" if key == "fm05" else "step")
        qs[key] = q
        rs.append(r)
        weights[fold+"_"+key+"_Q"] = q
        weights[fold+"_"+key+"_innovation_mean"] = mean
    assert rs[0] == rs[1]
    weights[fold+"_R"] = np.array(rs[0])
    weights[fold+"_train_source_row"] = source
    direct = calibrate_direct(data, ids, heads)
    for cut, values in direct.items():
        flow.store(weights, f"{fold}_direct{cut}", values)
    return enc, reader, models, qs, rs[0], heads, direct


def latent_path(z, obs_cut, reader, maps, q, r, cut, inhibited, accumulate, update):
    h = reader["coef"][:, 0] / reader["scale"]
    p = np.zeros((2, 2))
    means, sds = [], []
    for t, (a, b) in zip(flow.TIMES, maps):
        if update and t == cut:
            s = float(h @ p @ h + r)
            gain = (p @ h)/s if s > 0 else np.zeros(2)
            z = z + (obs_cut - flow.apply(reader, z)[:, 0])[:, None] * gain
            j = np.eye(2) - np.outer(gain, h)
            p = j @ p @ j.T + r*np.outer(gain, gain)
        z = z @ a + b
        noise = q[2 if inhibited and t >= cut else 1]
        p = (a.T @ p @ a + noise) if accumulate else noise
        means.append(flow.apply(reader, z)[:, 0])
        sds.append(math.sqrt(max(0., float(h @ p @ h + r))))
    return np.column_stack(means), np.broadcast_to(sds, (len(z), len(sds)))


def predict(data, ids, fit, dose, cut):
    enc, reader, models, qs, r, heads, calibration = fit
    z0 = flow.encode(enc, data["x"][ids, 0])
    k = (cut-flow.NODES[0])//5
    at_cut = data["obs"][ids, k]
    factual = (data["arm"][ids] == "inhibit")[:, None]
    out = {"truth": data["obs"][ids, 1:], "cut_observation": at_cut}
    def store(name, cont, inhib):
        for suffix, c, i in zip(("", "_sd"), cont, inhib):
            out[name+suffix] = np.where(factual, i, c)
            out[name+"_if_continue"+suffix] = c
            out[name+"_if_inhibit"+suffix] = i
    for key in ("fm05", "teacher"):
        kind = "fm" if key == "fm05" else "step"
        maps = [flow.maps(models[key], kind, np.log1p(dose)/np.log(11), a, cut, 4) for a in (False, True)]
        for acc in (True, False):
            for update in (False, True):
                name = key + ("" if acc else "_noacc") + ("_update" if update else "")
                paths = [latent_path(z0, at_cut, reader, maps[i], qs[key], r, cut, bool(i), acc, update) for i in (0, 1)]
                store(name, *paths)
        np.testing.assert_array_equal(out[key], out[key+"_noacc"])
    g0, early_g1 = direct_curves(heads, data, ids)
    g1 = g0.copy()
    early, n = (flow.EARLY-flow.NODES[0])//5, len(flow.TIMES)-k
    if cut == flow.EARLY:
        g1[:, k:] = early_g1[:, k:]
    else:
        g1[:, k:] += early_g1[:, early:early+n] - g0[:, early:early+n]
    innovation = at_cut - g0[:, k-1]
    var = calibration[cut]
    for update in (False, True):
        paths = []
        for tag, curve in (("0", g0), ("1", g1)):
            mean = curve.copy()
            if update:
                mean[:, k:] += innovation[:, None]*var["beta"+tag]
            v = var[("updated_" if update else "")+"v"+tag]
            paths.append((mean, np.broadcast_to(np.sqrt(v), mean.shape)))
        store("direct_raw" + ("_update" if update else ""), *paths)
    return out


def per_well(mu, sd, y):
    e = y-mu
    z = np.divide(e, sd, out=np.zeros_like(e), where=sd > 0)
    cdf = np.fromiter((.5*(1+math.erf(t/math.sqrt(2))) for t in z.flat), float, z.size).reshape(z.shape)
    phi = np.exp(-.5*z*z)/math.sqrt(2*math.pi)
    crps = np.where(sd > 0, sd*(z*(2*cdf-1) + 2*phi - 1/math.sqrt(math.pi)), np.abs(e))
    mixture_w1 = []
    for j in range(y.shape[1]):
        pred = (mu[:, j:j+1] + sd[:, j:j+1]*QUANTILES).ravel()
        mixture_w1.append(np.mean(np.abs(np.sort(pred) - np.repeat(np.sort(y[:, j]), M))))
    return np.array([np.mean(e*e), np.mean(crps), np.mean(abs(e) <= Z80*sd), 2*Z80*np.mean(sd),
                     np.mean(mixture_w1), np.mean(abs(np.sort(mu, axis=0)-np.sort(y, axis=0))),
                     BOUND*np.mean(sd)])


def score(output, cut):
    k = (cut-flow.NODES[0])//5
    strata, day_scores, differences = [], {}, {}
    for day in np.unique(output["date"]):
        by_arm = {}
        for arm in ("continue", "inhibit"):
            i = np.flatnonzero((output["arm"] == arm) & (output["date"] == day))
            units = np.column_stack((output["plate"][i], output["well"][i]))
            groups = [i[(units == unit).all(axis=1)] for unit in np.unique(units, axis=0)]
            if not groups:
                raise ValueError(f"No {arm} well on date {day}")
            records = {}
            arm_deltas = {}
            truth = output["truth"]
            for method in METHODS:
                per = []
                for g in groups:
                    result = per_well(output[method][g, k:], output[method+"_sd"][g, k:], truth[g, k:])
                    per.append(result)
                    strata.append(dict(date=str(day), arm=arm, plate=str(output["plate"][g[0]]),
                                       well=str(output["well"][g[0]]), cells=len(g), method=method, values=result.tolist()))
                records[method] = np.mean(per, axis=0).tolist()
                arm_deltas[method] = np.mean([
                    (output[method+"_if_inhibit"][g,k:] - output[method+"_if_continue"][g,k:]).mean(axis=0)
                    for g in groups], axis=0)
            day_scores.setdefault(arm, {})[str(day)] = records
            arm_deltas["truth"] = np.mean([truth[g,k:].mean(axis=0) for g in groups], axis=0)
            by_arm[arm] = arm_deltas
        con, inh = by_arm["continue"], by_arm["inhibit"]
        real = inh["truth"] - con["truth"]
        differences[str(day)] = {m:float(np.sqrt(np.mean((.5*(con[m]+inh[m])-real)**2))) for m in METHODS}
    macro = {a:{m:np.mean([v[m] for v in days.values()], axis=0).tolist() for m in METHODS}
             for a, days in day_scores.items()}
    return dict(macro=macro, by_arm_date=day_scores, wells=strata, branch_rmse_by_date=differences,
                branch_macro={m:float(np.mean([s[m] for s in differences.values()])) for m in METHODS})


def run(path, outdir, fits, dose, cut, reference=None):
    data, excluded = flow.load(path)
    keep = np.isclose(data["dose"], dose, rtol=0, atol=1e-7) & (
        (data["arm"] == "continue") | ((data["arm"] == "inhibit") & (data["cut"] == cut)))
    ids = np.flatnonzero(keep)
    if set(data["date"][ids]) != set(fits):
        raise ValueError("Dose panel does not match frozen test dates")
    pieces, groups, frozen_errors = {}, [], {}
    for day, model in fits.items():
        g = ids[data["date"][ids] == day]
        if set(data["arm"][g]) != {"continue", "inhibit"}:
            raise ValueError(f"Missing physical arm on date {day}")
        groups.append(g)
        values = predict(data, g, model, dose, cut)
        enc, reader, models, _, _, heads, _ = model
        original = shrink.predict(data, g, (enc, reader, models, {"raw": heads}), dose, cut)
        for method in ("fm05", "teacher", "direct_raw"):
            for suffix in ("", "_if_continue", "_if_inhibit"):
                key = method + suffix
                frozen_errors[key] = max(frozen_errors.get(key, 0.), shrink.check(values[key], original[key]))
        for key, value in values.items():
            pieces.setdefault(key, []).append(value)
    order = np.argsort(np.concatenate(groups), kind="stable")
    out = {key:np.concatenate(values)[order] for key, values in pieces.items()}
    out.update({k:data[k][ids] for k in ("date", "plate", "well", "arm", "dose", "source_row")})
    out.update(cut=np.full(len(ids), cut), original_cut=data["cut"][ids])
    errors = {}
    if reference:
        with np.load(reference, allow_pickle=False) as old:
            np.testing.assert_array_equal(out["source_row"], old["source_row"])
            for key in ("truth", "fm05", "teacher", "direct_raw"):
                errors[key] = shrink.check(out[key], old[key])
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir/"predictions.npz", **out)
    return score(out, cut), dict(cells=len(ids), excluded_in_source=excluded, cut=cut,
                                 max_abs_frozen_mean_replay_error=frozen_errors,
                                 max_abs_parent_prediction_error=errors), out["source_row"]


def main(args):
    parent = json.loads((args.shrink/"manifest.json").read_text(encoding="utf-8"))
    if shrink.digest(args.panel) != parent["input_sha256"] or shrink.digest(args.seen) != parent["extra_sha256"]:
        raise ValueError("Panel fingerprint does not match the frozen shrinkage experiment")
    data, _ = flow.load(args.panel)
    saved, fits = {}, {}
    with np.load(args.shrink/"weights.npz", allow_pickle=False) as reference:
        for fold, f in parent["folds"].items():
            day = f["held_date"]
            fits[day] = calibrate(data, reference, fold, day, saved)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/"weights.npz", **saved)
    metrics = {"order":["cell_mse", "normal_crps", "central80_coverage", "central80_width",
                        "mixture_w1", "mean_only_w1", "mixture_w1_absolute_error_bound"], "panels":{}}
    manifest = dict(folds={k:v["held_date"] for k,v in parent["folds"].items()},
                    q_classes=["natural","continued_egf","inhibited"], initial_covariance=0,
                    mixture_quantiles=M, mixture_quantization_constant=BOUND, panels={},
                    source_weights_sha256=shrink.digest(args.shrink/"weights.npz"),
                    new_sha256=shrink.digest(args.new), seen_sha256=parent["extra_sha256"])
    oldrows = data["source_row"]
    for label, path, dose, cut in (("dose0.3164_18h", args.seen, .3164, 179),
                                    ("dose0.1_17h", args.new, .1, 169)):
        ref = args.shrink/label/"predictions.npz" if path == args.seen else None
        score_data, description, rows = run(path, args.out/label, fits, dose, cut, ref)
        if len(np.intersect1d(oldrows, rows)):
            raise ValueError("A validation condition reused source rows from an earlier panel")
        oldrows = np.union1d(oldrows, rows)
        metrics["panels"][label] = score_data
        manifest["panels"][label] = description
    for name, obj in (("metrics", metrics), ("manifest", manifest)):
        (args.out/(name+".json")).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "shrink", "seen", "new", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    main(p.parse_args())
