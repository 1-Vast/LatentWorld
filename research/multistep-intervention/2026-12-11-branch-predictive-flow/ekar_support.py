"""Held-date branch geometry, cross-date signal and nested same-information direct controls."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import ekar_flow as base


PENALTIES = (.001, .01, .1, 1.)
BUDGETS = ("open", "update")
FLOW = ("plain_open", "metric_open")


def dictionary(x, degree):
    if degree == 1:
        return x
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((x, x[:, i]*x[:, j]))


def inputs(d, budget):
    b = d["blocks"]
    return b[:, :3] if budget == "open" else np.column_stack((b[:, :3], b[:, 20:23]))


def direct_fit(d, budget, degree, penalty):
    x = inputs(d, budget)
    y = d["blocks"][:, 23:]-d["blocks"][:, 22:23]
    w = base.weights(d)
    model = dict(degree=np.array(degree), penalty=np.array(penalty))
    for a in range(2):
        keep = d["arm"] == a
        wt = w[keep]/w[keep].sum()
        raw = x[keep]
        mu = wt@raw
        sd = np.sqrt(wt@(raw-mu)**2)
        sd[sd < 1e-8] = 1.
        f = dictionary((raw-mu)/sd, degree)
        xm, ym = wt@f, wt@y[keep]
        xs = np.sqrt(wt@(f-xm)**2)
        xs[xs < 1e-8] = 1.
        f = (f-xm)/xs
        coef = np.linalg.solve(f.T@(wt[:, None]*f)+penalty*np.eye(f.shape[1]),
                               f.T@(wt[:, None]*(y[keep]-ym)))
        for key, value in dict(raw_mean=mu, raw_scale=sd, feature_mean=xm, feature_scale=xs,
                               intercept=ym, coef=coef).items():
            model[f"a{a}_{key}"] = value
    return model


def direct_predict(x, model):
    arms = []
    for a in range(2):
        p = f"a{a}_"
        raw = (x-model[p+"raw_mean"])/model[p+"raw_scale"]
        f = (dictionary(raw, int(model["degree"]))-model[p+"feature_mean"])/model[p+"feature_scale"]
        arms.append(f@model[p+"coef"]+model[p+"intercept"])
    return np.stack(arms, axis=1)


def select_direct(d, budget):
    days = np.unique(d["day"])
    assert len(days) == 2
    trials = []
    for degree, penalty in itertools.product((1, 2), PENALTIES):
        losses = []
        for day in days:
            train, val = (base.subset(d, d["day"] != day), base.subset(d, d["day"] == day))
            m = direct_fit(train, budget, degree, penalty)
            both = direct_predict(inputs(val, budget), m)
            truth = val["blocks"][:, 23:]-val["blocks"][:, 22:23]
            err = both[np.arange(len(truth)), val["arm"]]-truth
            losses.append(float(base.weights(val) @ np.mean(err**2, axis=1)))
        trials.append(dict(degree=degree, penalty=penalty, validation_mse=losses, mean_mse=np.mean(losses)))
    best = min(trials, key=lambda v: v["mean_mse"])
    model = direct_fit(d, budget, best["degree"], best["penalty"])
    ncoef = sum(model[f"a{a}_coef"].size + model[f"a{a}_intercept"].size for a in range(2))
    return model, dict(inner_validation_days=days.tolist(), trials=trials, degree=best["degree"],
                       penalty=best["penalty"], fitted_slope_and_intercept_count=ncoef)


def differences(values, indices, day):
    # [pair, actual arm, quantile, horizon]. Each eligible physical well has equal weight.
    q = base.quantile_panel(values, indices)
    out = np.full((len(base.PAIRS), 2, len(base.Q), values.shape[1]), np.nan)
    for p, (g, j) in enumerate(base.PAIRS):
        for a in range(2):
            if (day,a,g) in q and (day,a,j) in q:
                out[p, a] = q[day,a,g]-q[day,a,j]
    return out


def mid_geometry(z, indices, day):
    q = base.quantile_panel(z, indices)
    profiles = np.full((4, len(base.Q), z.shape[1]), np.nan)
    for g in range(4):
        if (day,0,g) in q and (day,1,g) in q:
            profiles[g] = (q[day,0,g]+q[day,1,g])/2
    distances = np.asarray([np.mean((profiles[g]-profiles[j])**2) for g,j in base.PAIRS])
    return profiles, distances


def rank_corr(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    def ranks(v):
        return np.array([(v<t).sum()+.5*(v==t).sum() for t in v])
    return float(np.corrcoef(ranks(x), ranks(y))[0,1])


def finite_mean(values):
    values = np.asarray(values, dtype=float)
    good = np.isfinite(values)
    return float(values[good].mean()) if good.any() else None


def train_reference(d, w):
    idx, _ = base.observation_groups(d, base.groups(d["blocks"][:, :3], w["cutoffs"]))
    v = (d["blocks"][:,23:]-d["blocks"][:,22:23])[:,base.H]/w["scale"]
    signed = np.stack([differences(v, idx, day) for day in w["training_dates"]])
    cross = (signed[0]*signed[1]).mean(axis=(2,3))
    np.testing.assert_allclose(cross, w["cross_arm"], rtol=1e-12, atol=1e-12, equal_nan=True)
    target = np.maximum(cross, 0).max(axis=1)
    np.testing.assert_allclose(target, w["target"], rtol=1e-12, atol=1e-12, equal_nan=True)
    return signed, cross, target


def geometry(test, p, w, signed, cross, target, strong):
    day, = np.unique(test["day"])
    scale = float(w["scale"])
    idx, cover = base.observation_groups(test, p["stratum"])
    measured = differences(p["truth_delta"][:,base.H]/scale, idx, day)
    arm_dist = (measured**2).mean(axis=(2,3))
    target_test = arm_dist.max(1)  # NaN if either actual arm is missing.
    unit = signed.mean(0)
    size = np.sqrt((unit**2).mean(axis=(2,3)))
    unit = np.divide(unit, size[:,:,None,None], out=np.full_like(unit, np.nan),
                     where=size[:,:,None,None]>0)
    observed_proj = (unit*measured).mean(axis=(2,3))
    archive = dict(pair_ids=np.asarray(base.PAIRS), training_diff=signed, training_cross=cross,
                   training_target=target, held_diff=measured, held_arm_distance=arm_dist,
                   held_target=target_test, train_unit_rms_direction=unit, held_projection=observed_proj,
                   scale=scale, train_days=w["training_dates"], held_day=day, cutoffs=w["cutoffs"])
    signatures = {}
    states = {m: p[m+"_cut_z"] for m in FLOW}
    states["origin_level_slope"] = np.column_stack((p["origin"][:,2]-w["center"],
                                                      p["origin"][:,2]-p["origin"][:,1]))/scale
    for m, z in states.items():
        profile, signatures[m] = mid_geometry(z, idx, day)
        archive[m+"_profile"], archive[m+"_distance"] = profile, signatures[m]
    valid = np.isfinite(target) & np.isfinite(target_test)
    for x in signatures.values():
        valid &= np.isfinite(x)
    pos = np.flatnonzero(valid)
    agreeing = valid[:,None] & (cross>0) & np.isfinite(observed_proj)
    stats = dict(pair_count=len(pos), consistent_pair_arms=int(agreeing.sum()),
                 held_squared_distance=finite_mean(target_test[valid]),
                 training_vs_held_rank=rank_corr(target[pos],target_test[pos]),
                 signed_held_projection_on_agreeing_train_directions=finite_mean(observed_proj[agreeing]),
                 positive_held_projection_fraction=finite_mean(observed_proj[agreeing]>0),
                 arm_direction={}, geometry={}, downstream_projection={}, extremes={}, zero_target_pairs={})
    archive["common_pair_mask"], archive["positive_train_cross_mask"] = valid, agreeing
    for a, arm in enumerate(base.ARMS):
        confirm = agreeing[:,a]
        stats["arm_direction"][arm] = dict(count=int(confirm.sum()),
            training_direction_rms=finite_mean(size[confirm,a]),
            signed_held_projection=finite_mean(observed_proj[confirm,a]),
            positive_held_projection_fraction=finite_mean(observed_proj[confirm,a]>0))
    stats["pairs"] = []
    for i, pair in enumerate(base.PAIRS):
        stats["pairs"].append(dict(strata=pair, common_support=bool(valid[i]),
            training_target=finite_mean(target[i]), held_squared_distance=finite_mean(target_test[i]),
            train_cross_by_arm=[finite_mean(v) for v in cross[i]],
            held_squared_distance_by_arm=[finite_mean(v) for v in arm_dist[i]],
            signed_held_projection_by_arm=[finite_mean(v) for v in observed_proj[i]],
            cut_state_distance={m:finite_mean(x[i]) for m,x in signatures.items()}))
    for m, values in signatures.items():
        stats["geometry"][m] = dict(rank_vs_held=rank_corr(values[pos],target_test[pos]),
            mse_vs_held=finite_mean((values[pos]-target_test[pos])**2), mean=finite_mean(values[pos]))
    if len(pos):
        for name, limit in (("training_nearest", min(target[pos])), ("training_farthest", max(target[pos]))):
            chosen = pos[target[pos]==limit]  # Include all exact ties, including ties at zero.
            stats["extremes"][name] = dict(pairs=[base.PAIRS[i] for i in chosen],
                training_distance=float(limit), held_distance=finite_mean(target_test[chosen]),
                latent={m:finite_mean(x[chosen]) for m,x in signatures.items()})
    zero = valid & (target==0)
    stats["zero_target_pairs"] = dict(count=int(zero.sum()), held_distance=finite_mean(target_test[zero]),
                                     latent={m:finite_mean(x[zero]) for m,x in signatures.items()})
    forecasts = {m:p[m+"_arm_delta"] for m in (*FLOW,"common","direct")}
    forecasts.update(strong)
    for m,both in forecasts.items():
        factual = both[np.arange(len(test["arm"])), test["arm"]]
        fitted = differences(factual[:,base.H]/scale, idx, day)
        proj = (unit*fitted).mean(axis=(2,3))
        archive[m+"_downstream_diff"], archive[m+"_downstream_projection"] = fitted, proj
        stats["downstream_projection"][m] = dict(predicted_projection=finite_mean(proj[agreeing]),
            mse_to_measured_projection=finite_mean((proj[agreeing]-observed_proj[agreeing])**2))
    return archive, stats, cover


def main(args):
    main_report = json.loads((args.run/"summary.json").read_bytes())
    source, _ = base.load(args.panels/"dose10.npz")
    days = np.unique(source["day"])
    if len(days)!=3:
        raise ValueError("Expected three whole dates")
    args.out.mkdir(exist_ok=True, parents=True)
    report = dict(fits={}, test={}, macro={}, geometry_macro={},
        scope="Post hoc finite-sample diagnostics. Single held day squared differences contain sampling noise. Clipped zero training target is not equivalence. Six dependent layer pairs share four strata and wells. Date macros average available day values; two doses share the same three days.",
        units="Primary outcome errors are on the original calibrated reporter scale. Geometry uses the outer training origin-level SD; held squared distances are in squared SD. Direction uses the RMS-normalized two-day mean signed 9-vector oriented lower minus higher stratum index; only positive train-day inner products enter confirmation.",
        capacity="plain and metric each have 14 fitted parameters and two cut coordinates. origin_level_slope has two input-defined coordinates and no fitted map. Each direct model has independent arm heads and eight output blocks. Polynomial scalers use only fitting cells. Inner selection minimizes mean held training-day factual MSE.")
    fitted = {}
    for day in days:
        train = base.subset(source, source["day"]!=day)
        fold = args.run/f"held_{day}"
        dest = args.out/f"held_{day}"
        dest.mkdir(exist_ok=True)
        with np.load(fold/"weights.npz", allow_pickle=False) as obj:
            w = {k:obj[k] for k in ("center","scale","cutoffs","training_dates","training_source_rows","cross_arm","target")}
        np.testing.assert_array_equal(w["training_source_rows"], train["source_row"])
        np.testing.assert_array_equal(w["training_dates"], np.unique(train["day"]))
        models, params, selection = {}, {}, {}
        for budget in BUDGETS:
            key = "nested_"+budget
            models[key], selection[key] = select_direct(train,budget)
            params.update({key+"_"+k:v for k,v in models[key].items()})
        np.savez_compressed(dest/"direct_weights.npz", training_source_rows=train["source_row"],
                            training_days=w["training_dates"], **params)
        fitted[day] = (w, *train_reference(train,w), models)
        report["fits"][day] = dict(selection=selection, training_scale=float(w["scale"]),
                                   source_weights_sha=base.sha(fold/"weights.npz"))
    for dose in ("dose10","dose1"):
        path = args.panels/(dose+".npz")
        if base.sha(path)!=main_report["panel_sha256"][dose]:
            raise ValueError("Panel digest differs from archived experiment")
        data = source if dose=="dose10" else base.load(path)[0]
        by_day = {}
        for day in days:
            test = base.subset(data, data["day"]==day)
            w, signed, cross, target, models = fitted[day]
            path_pred = args.run/f"held_{day}"/(dose+"_predictions.npz")
            if base.sha(path_pred)!=main_report["test"][dose][day]["prediction_sha256"]:
                raise ValueError("Parent prediction digest differs")
            with np.load(path_pred, allow_pickle=False) as p:
                np.testing.assert_array_equal(test["source_row"], p["source_row"])
                np.testing.assert_array_equal(p["stratum"], base.groups(test["blocks"][:,:3], w["cutoffs"]))
                np.testing.assert_array_equal(p["truth_delta"], test["blocks"][:,23:]-test["blocks"][:,22:23])
                strong = {"nested_"+b:direct_predict(inputs(test,b),models["nested_"+b]) for b in BUDGETS}
                geo, diagnostic, coverage = geometry(test,p,w,signed,cross,target,strong)
                score = base.summarize(test,p,strong)
                dest = args.out/f"held_{day}"
                np.savez_compressed(dest/(dose+"_support.npz"), **geo)
                np.savez_compressed(dest/(dose+"_direct_predictions.npz"), source_row=p["source_row"], day=p["day"],
                                    well=p["well"], arm=p["arm"], truth_delta=p["truth_delta"], stratum=p["stratum"],
                                    **{m+"_arm_delta":delta for m,delta in strong.items()})
                by_day[day] = dict(diagnostic=diagnostic, stratum_support=coverage, direct=score)
        report["test"][dose] = by_day
        keys = ("change_rmse","quantile_rmse","shared_branch_rmse","factual_branch_rmse")
        report["macro"][dose] = {m:{k:finite_mean([r["direct"]["scores"][m][k] for r in by_day.values()])
                                    for k in keys} for m in strong}
        def date_mean(seq):
            vals = [x for x in seq if x is not None]
            return dict(value=finite_mean(vals), dates=len(vals))
        stats = [r["diagnostic"] for r in by_day.values()]
        macro = {k:date_mean([v[k] for v in stats]) for k in ("held_squared_distance","training_vs_held_rank",
            "signed_held_projection_on_agreeing_train_directions","positive_held_projection_fraction")}
        for key in ("geometry","downstream_projection"):
            macro[key] = {m:{k:date_mean([v[key][m][k] for v in stats]) for k in item}
                          for m,item in stats[0][key].items()}
        macro["arm_direction"] = {a:{k:date_mean([v["arm_direction"][a][k] for v in stats])
            for k in ("training_direction_rms","signed_held_projection","positive_held_projection_fraction")}
            for a in base.ARMS}
        macro["extremes"] = {k:date_mean([v["extremes"].get(k,{}).get("held_distance") for v in stats])
                             for k in ("training_nearest","training_farthest")}
        macro["zero_target_held_distance"] = date_mean([v["zero_target_pairs"]["held_distance"] for v in stats])
        report["geometry_macro"][dose] = macro
    (args.out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("panels","run","out"):
        cli.add_argument("--"+key, type=Path, required=True)
    main(cli.parse_args())
