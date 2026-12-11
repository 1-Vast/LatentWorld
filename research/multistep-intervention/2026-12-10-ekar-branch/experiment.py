"""Leave one acquisition date out in the EGF continuation / MEK inhibition experiment."""
import argparse
import json
from pathlib import Path

import numpy as np


def equal_weights(date, plate, well):
    """Equal weight to dates, plates within date, wells within plate and cells within well."""
    _, d = np.unique(date, return_inverse=True)
    _, p = np.unique(np.column_stack((date, plate)), axis=0, return_inverse=True)
    _, w = np.unique(np.column_stack((date, plate, well)), axis=0, return_inverse=True)
    p_first = np.unique(p, return_index=True)[1]
    w_first = np.unique(w, return_index=True)[1]
    return 1 / (len(np.unique(d)) * np.bincount(d[p_first])[d] *
                np.bincount(p[w_first])[p] * np.bincount(w)[w])


def fit(x, y, weights, penalty):
    weights = weights / weights.sum()
    mean = weights @ x
    scale = np.sqrt(weights @ ((x - mean) ** 2))
    scale[scale < 1e-8] = 1
    z = (x - mean) / scale
    bias = weights @ y
    coef = np.linalg.solve(z.T @ (weights[:, None] * z) + penalty * np.eye(z.shape[1]),
                           z.T @ (weights[:, None] * (y - bias)))
    return dict(mean=mean, scale=scale, bias=bias, coef=coef)


def evaluate(model, x):
    return (x - model["mean"]) / model["scale"] @ model["coef"] + model["bias"]


def shape(state):
    now, prev, oldest = state.T
    return np.column_stack((now, now - prev, prev - oldest))


def features(state, treated):
    v = shape(state)
    return np.column_stack((v, treated, treated[:, None] * v))


def transition_features(state, treated, t, args):
    a = treated * (t >= args.cut)
    age = (t - args.event) / (args.horizon + 1 - args.event)
    since = max(0, t - args.cut) / (args.horizon + 1 - args.cut)
    return np.column_stack((features(state, a), np.full(len(a), age),
                            np.full(len(a), age*age), a * since))


def advance(model, state, treated, t, args):
    delta = evaluate(model, transition_features(state, treated, t, args))
    return np.column_stack((state[:, 0] + delta[:, 0], state[:, :2]))


def integrate(model, state, treated, times, args):
    newest = []
    for t in times:
        state = advance(model, state, treated, t, args)
        newest.append(state[:, 0])
    return np.column_stack(newest), state


def record(weights, name, model):
    weights.update({f"{name}_{k}": v for k, v in model.items()})


def stored(weights, name):
    return {k: weights[f"{name}_{k}"] for k in ("mean", "scale", "bias", "coef")}


def weights_for(data, ids):
    return equal_weights(*(data[k][ids] for k in ("date", "plate", "well")))


def prepare(panel, args):
    s = args.stride
    if not (s > 0 and 3*s <= args.start and args.event <= args.start < args.cut <= args.horizon
            and args.horizon < panel["y"].shape[1]
            and (args.cut - args.start) % s == 0 and (args.horizon + 1 - args.cut) % s == 0):
        raise ValueError("Use complete stride blocks before cut and through the inclusive horizon")
    y = panel["y"]
    edges = np.arange(args.start - 3*s, args.horizon + 1, s)
    blocks = np.column_stack([np.mean(y[:, t:t+s], axis=1, dtype=np.float64) for t in edges])
    meta = {k: panel[k].astype(str) for k in ("plate", "well", "arm")}
    date = panel["date"].astype(str) if "date" in panel else meta["plate"]
    complete = np.isfinite(blocks).all(axis=1)
    eligible = np.isin(meta["arm"], ["continue", "inhibit"])
    ids = np.flatnonzero(complete & eligible)
    if not len(ids):
        raise ValueError("No complete eligible trajectories in this frame window")
    for group in np.unique(np.column_stack((date, meta["plate"], meta["well"])), axis=0):
        mask = (date == group[0]) & (meta["plate"] == group[1]) & (meta["well"] == group[2])
        if len(np.unique(meta["arm"][mask & eligible])) > 1:
            raise ValueError(f"Ambiguous treatment assignment within physical well {group}")
    data = {k: v[ids] for k, v in meta.items()}
    data.update(date=date[ids], source_index=ids, blocks=blocks[ids], treated=(data["arm"] == "inhibit").astype(float))
    has_protein = "proteins" in panel and "protein_names" in panel
    data["proteins"] = panel["proteins"][ids].astype(float) if has_protein else np.empty((len(ids), 0))
    data["protein_names"] = panel["protein_names"].astype(str) if has_protein else np.array([], dtype=str)
    assert data["proteins"].shape == (len(ids), len(data["protein_names"]))
    support = []
    for day, plate, well, arm in np.unique(np.column_stack((date, *meta.values())), axis=0):
        mask = (date == day) & (meta["plate"] == plate) & (meta["well"] == well) & (meta["arm"] == arm)
        support.append(dict(date=day, plate=plate, well=well, arm=arm, raw=int(mask.sum()),
                            included=int((mask & complete & eligible).sum())))
    return data, support


def fold(train, test, data, steps, m, args, saved, tag):
    b = data["blocks"]
    observed = [b[:, j:j+3][:, ::-1] for j in range(len(steps) + 1)]
    start, mid = observed[0], observed[m]
    a = data["treated"]
    if train is not None:
        w = weights_for(data, train)
        x = np.vstack([transition_features(observed[j][train], a[train], t, args)
                       for j, t in enumerate(steps)])
        delta = np.concatenate([b[train, j+3] - observed[j][train, 0] for j in range(len(steps))])[:, None]
        record(saved, tag + "_step", fit(x, delta, np.tile(w, len(steps)), args.ridge))
    model = stored(saved, tag + "_step")
    prefix, predicted_mid = integrate(model, start[test], a[test], steps[:m], args)
    swap = np.full_like(predicted_mid, np.nan)
    donor = np.full(len(test), -1, dtype=int)
    units = np.column_stack((data["plate"][test], data["well"][test]))
    for unit in np.unique(units, axis=0):
        idx = np.flatnonzero((units == unit).all(axis=1))
        if len(idx) > 1:
            donor[idx] = test[np.roll(idx, 1)]
            swap[idx] = start[test[idx]] + (predicted_mid[np.roll(idx, 1)] - start[donor[idx]])
    out = dict(prefix=prefix, predicted_mid=predicted_mid, swapped_mid=swap, swap_donor=donor)
    end_state = {}
    for key, state in (("open", predicted_mid), ("swap", swap), ("skip", start[test]), ("restart", mid[test])):
        out[key], end_state[key] = integrate(model, state, a[test], steps[m:], args)
    # The two queries only receive source observations and the planned schedule.
    # Re-run the whole prefix with each later intervention as an exact invariance check.
    for action, label in ((0, "continue"), (1, "inhibit")):
        planned = np.full(len(test), action, dtype=float)
        check_prefix, check_mid = integrate(model, start[test], planned, steps[:m], args)
        np.testing.assert_array_equal(check_prefix, prefix)
        np.testing.assert_array_equal(check_mid, predicted_mid)
        forced, _ = integrate(model, predicted_mid, planned, steps[m:], args)
        out["open_if_" + label] = forced
        factual = a[test] == action
        np.testing.assert_allclose(forced[factual], out["open"][factual], rtol=0, atol=1e-12)
    true_post = b[:, 3+m:]
    for key, state in (("direct", start), ("restart_direct", mid)):
        # One horizon-specific readout per subsequent time block from identical legal history.
        if train is not None:
            mod = fit(features(state[train], a[train]), true_post[train] - state[train, :1], w, args.ridge)
            record(saved, tag + "_" + key, mod)
        mod = stored(saved, tag + "_" + key)
        out[key] = state[test, :1] + evaluate(mod, features(state[test], a[test]))
        if key == "direct":
            for action, label in ((0, "continue"), (1, "inhibit")):
                planned = np.full(len(test), action, dtype=float)
                forced = state[test, :1] + evaluate(mod, features(state[test], planned))
                out["direct_if_" + label] = forced
                factual = a[test] == action
                np.testing.assert_allclose(forced[factual], out["direct"][factual], rtol=0, atol=1e-12)
    out["carry"] = np.tile(start[test, :1], (1, true_post.shape[1]))
    out["common"] = np.empty_like(out["open"])
    out["common_abs"] = np.empty_like(out["open"])
    for arm in (0, 1):
        te = a[test] == arm
        if train is not None:
            tr = train[a[train] == arm]
            wa = weights_for(data, tr)
            saved[f"{tag}_common_abs_{arm}"] = wa @ true_post[tr]
            saved[f"{tag}_common_delta_{arm}"] = wa @ (true_post[tr] - start[tr, :1])
        out["common_abs"][te] = saved[f"{tag}_common_abs_{arm}"]
        out["common"][te] = start[test[te], :1] + saved[f"{tag}_common_delta_{arm}"]
    markers = data["proteins"]
    if markers.shape[1]:
        routes = dict(end_state, observed_terminal=observed[-1][test])
        pkeys = [*routes, "direct"]
        for key in pkeys:
            out["protein_" + key] = np.full((len(test), markers.shape[1]), np.nan)
        if train is not None:
            saved[tag + "_protein_scale"] = np.full(markers.shape[1], np.nan)
        for p in range(markers.shape[1]):
            obs_key = f"{tag}_protein_{p}_obs"
            direct_key = f"{tag}_protein_{p}_direct"
            if train is not None:
                ids = train[np.isfinite(markers[train, p])]
                if not len(ids) or len(np.unique(a[ids])) < 2:
                    continue
                wp = weights_for(data, ids)
                y = markers[ids, p:p+1]
                s = float(np.sqrt(wp @ ((y[:, 0] - wp @ y[:, 0])**2)))
                if s > 1e-8:
                    saved[tag + "_protein_scale"][p] = s
                record(saved, obs_key, fit(shape(observed[-1][ids]), y, wp, args.ridge))
                record(saved, direct_key, fit(features(start[ids], a[ids]), y, wp, args.ridge))
            if obs_key + "_mean" not in saved:
                continue
            obs, direct = stored(saved, obs_key), stored(saved, direct_key)
            for key, state in routes.items():
                out["protein_" + key][:, p] = evaluate(obs, shape(state))[:, 0]
            out["protein_direct"][:, p] = evaluate(direct, features(start[test], a[test]))[:, 0]
        out["protein_scale"] = np.tile(saved[tag + "_protein_scale"], (len(test), 1))
    return out


def assess(data, pred, target, test, args):
    methods = ("open", "direct", "common", "common_abs", "carry", "skip", "swap", "restart", "restart_direct")
    units = np.column_stack([data[k][test] for k in ("date", "plate", "well", "arm")])
    records = []
    for day, plate, well, arm in np.unique(units, axis=0):
        i = (units == [day, plate, well, arm]).all(axis=1)
        unit = dict(date=day, plate=plate, well=well, arm=arm, cells=int(i.sum()), scores={})
        for key in methods:
            err = pred[key][i] - target[i]
            if np.isfinite(err).all():
                mse = np.mean(err**2, axis=0)
                unit["scores"][key] = dict(mse=float(mse.mean()), final_mse=float(mse[-1]),
                                           trajectory_mse=mse.tolist())
        if "protein_scale" in pred:
            proteins = {}
            for key in ("open", "direct", "swap", "skip", "restart", "observed_terminal"):
                err = (pred["protein_" + key][i] - data["proteins"][test[i]]) / pred["protein_scale"][i]
                count = np.isfinite(err).sum(axis=0)
                values = np.nansum(err**2, axis=0) / np.maximum(1, count)
                proteins[key] = [float(v) if n else None for v, n in zip(values, count)]
                proteins[key + "_n"] = count.tolist()
            unit["protein_standardized_mse"] = proteins
        records.append(unit)
    macros = {}
    for arm in ("continue", "inhibit"):
        by_day = {}
        for day in np.unique(data["date"][test]):
            active = [r for r in records if r["date"] == day and r["arm"] == arm]
            if not active:
                continue
            by_day[str(day)] = {}
            for key in methods:
                if any(key not in r["scores"] for r in active):
                    continue
                vals = []
                for plate in sorted({r["plate"] for r in active}):
                    vals.append(np.mean([[r["scores"][key][m] for m in ("mse", "final_mse")]
                                         for r in active if r["plate"] == plate], axis=0))
                by_day[str(day)][key] = np.mean(vals, axis=0).tolist()
        macros[arm] = {"by_date": by_day, "means": {}}
        for key in methods:
            if by_day and all(key in v for v in by_day.values()):
                macros[arm]["means"][key] = np.mean([v[key] for v in by_day.values()], axis=0).tolist()
    return records, macros


def branch_contrasts(data, pred, target, test):
    """Compare a two-arm group difference to counterfactual queries on a common source mix."""
    by_date = {}
    for day in np.unique(data["date"][test]):
        means = {}
        for arm in ("continue", "inhibit"):
            local = np.flatnonzero((data["date"][test] == day) & (data["arm"][test] == arm))
            if not len(local):
                continue
            inds = test[local]
            wells, well_id = np.unique(np.column_stack((data["plate"][inds], data["well"][inds])),
                                       axis=0, return_inverse=True)
            w = 1 / (len(wells) * np.bincount(well_id)[well_id])
            values = {"observed": w @ target[local],
                      "source": w @ data["blocks"][inds, :3][:, ::-1], "wells": len(wells)}
            for key in ("open", "direct"):
                delta = pred[key + "_if_inhibit"][local] - pred[key + "_if_continue"][local]
                values[key] = w @ delta
            means[arm] = values
        if len(means) < 2:
            continue
        cont, inhib = means["continue"], means["inhibit"]
        factual_difference = inhib["observed"] - cont["observed"]
        entry = {"wells": {k: v["wells"] for k, v in means.items()},
                 "source_difference_latest_first": (inhib["source"] - cont["source"]).tolist(),
                 "observed_difference": factual_difference.tolist()}
        for key in ("open", "direct"):
            delta = 0.5 * (inhib[key] + cont[key])
            entry[key] = {"predicted_difference": delta.tolist(),
                          "rmse": float(np.sqrt(np.mean((delta - factual_difference)**2)))}
        by_date[str(day)] = entry
    macro = {k: float(np.mean([v[k]["rmse"] for v in by_date.values()]))
             for k in ("open", "direct")} if by_date else {}
    return {"by_date": by_date, "mean_date_rmse": macro, "direction": "inhibit_minus_continue",
            "unit": "physical wells equally weighted within each arm; equal-arm source mixture"}


def run_dataset(path, out, args, saved, primary_folds=None, marker_order=None):
    with np.load(path, allow_pickle=False) as panel:
        data, support = prepare(panel, args)
        date_source = "date" if "date" in panel else "plate"
    if marker_order is not None and marker_order != data["protein_names"].tolist():
        raise ValueError("Transfer requires the same ordered protein names as training")
    steps = np.arange(args.start, args.horizon + 1, args.stride)
    m = (args.cut - args.start) // args.stride
    summary = dict(date_source=date_source, ridge=args.ridge, coverage=support, folds=[],
                   frames={k: getattr(args, k) for k in ("event", "start", "cut", "horizon", "stride")},
                   score_columns=["post_cut_mse", "last_block_mse"],
                   protein_names=data["protein_names"].tolist())
    collected, held = {}, []
    summary["fit_mode"] = "date_holdout" if primary_folds is None else "frozen_date_matched_transfer"
    for idx, day in enumerate(np.unique(data["date"])):
        te = np.flatnonzero(data["date"] == day)
        tr = np.flatnonzero(data["date"] != day)
        arms = np.unique(data["arm"][tr]).tolist()
        entry = dict(date=day, train_arms=arms, test_arms=np.unique(data["arm"][te]).tolist(), weight_prefix=f"f{idx}")
        entry["scored"] = len(arms) == 2
        summary["folds"].append(entry)
        if primary_folds is not None:
            source = primary_folds.get(day)
            entry.update(train_arms=source["train_arms"] if source else [],
                         weight_prefix=source["weight_prefix"] if source else "",
                         scored=bool(source and source["scored"]))
        if not entry["scored"]:
            continue
        res = fold(tr if primary_folds is None else None, te, data, steps, m, args, saved, entry["weight_prefix"])
        held.append(te)
        for key, v in res.items():
            collected.setdefault(key, []).append(v)
    out.mkdir(parents=True, exist_ok=True)
    if held:
        test = np.concatenate(held)
        pred = {k: np.concatenate(v) for k, v in collected.items()}
        donor = pred["swap_donor"]
        pred["swap_donor_source_index"] = np.where(donor < 0, -1, data["source_index"][np.maximum(0, donor)])
        truth = data["blocks"][test, 3+m:]
        summary["units"], summary["arm_macro"] = assess(data, pred, truth, test, args)
        summary["branch_contrast"] = branch_contrasts(data, pred, truth, test)
        summary["prefix_invariance"] = {"forced_suffixes": ["continue", "inhibit"],
                                        "source_cells_checked": len(test), "exact": True,
                                        "checked": ["every predicted prefix block", "all midpoint coordinates"]}
        np.savez_compressed(out / "predictions.npz", **pred, truth=truth,
                            observed_mid=data["blocks"][test, m:m+3][:, ::-1],
                            start_state=data["blocks"][test, :3][:, ::-1], truth_prefix=data["blocks"][test, 3:3+m],
                            protein_truth=data["proteins"][test], protein_names=data["protein_names"],
                            **{k: data[k][test] for k in ("source_index", "date", "plate", "well", "arm")})
        if primary_folds is None:
            np.savez_compressed(out / "weights.npz", **saved)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(args):
    if args.ridge <= 0:
        raise ValueError("Ridge strength must be positive")
    saved = {}
    primary = run_dataset(args.panel, args.out, args, saved)
    if args.transfer:
        dates = {v["date"]: v for v in primary["folds"]}
        run_dataset(args.transfer, args.out / "transfer", args, saved, dates, primary["protein_names"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--transfer", type=Path)
    p.add_argument("--out", type=Path, required=True)
    for name in ("event", "start", "cut", "horizon"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--ridge", type=float, default=0.01)
    main(p.parse_args())
