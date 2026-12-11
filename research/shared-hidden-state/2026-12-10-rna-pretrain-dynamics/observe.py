"""Eight measured midpoint genes update a frozen predictive population state."""
import argparse
import json
from pathlib import Path

import numpy as np

import capacity as cap
import rna_flow as base


def select_panel(edges, weights):
    n = len(edges["split"])
    train = np.flatnonzero(edges["split"] == "train")
    shared = weights["shared_axes"]
    # Only training nodes enter ranking, including terminal nodes from training cultures.
    nodes = np.r_[train, n+train]
    raw = np.vstack([edges[k][np.ix_(train, shared)] for k in ("source_rna", "target_rna")])
    centered = raw-weights["rna_reference"][np.ix_(weights["stage_index"][nodes], shared)]
    w = weights["reader_node_weight"][nodes]
    np.testing.assert_allclose(w.sum(), 1.)
    var = w@(centered**2)
    order = np.lexsort((shared, -var))
    if len(order) < 8 or var[order[7]] <= 0:
        raise ValueError("Need eight nonconstant, jointly measured training genes")
    return shared[order[:8]], var


def direct_fit(parts, target, axes, tag, split, group, traj, eligible, save, prefix):
    """Per-study full-source direct ridge, with optional native and eight-gene blocks."""
    train, val = split == "train", split == "val"
    w = base.balance(group[train], traj[train])
    wv = base.balance(group[val], traj[val])
    root = np.sqrt(w)[:, None]
    keys, ix = np.unique(tag, axis=0, return_inverse=True)
    save[prefix+"_schedule"] = keys

    def residual(values, name):
        centers = []
        for k in range(len(keys)):
            rows = train & (ix == k)
            if not rows.any():
                raise ValueError("Unsupported direct schedule")
            centers.append(base.balance(group[rows], traj[rows])@values[rows])
        ref = np.stack(centers)
        resid = values-ref[ix]
        mu = w@resid[train]
        save[prefix+"_"+name+"_reference"] = ref
        save[prefix+"_"+name+"_mean"] = mu
        return resid-mu, ref[ix]+mu

    y, yref = residual(target, "target")
    wy = root*y[train]
    designs, weighted = [], []
    for name, block in zip(("source", "native", "panel"), parts):
        x, _ = residual(block, name)
        sd = np.sqrt(w@(x[train]**2))
        sd[sd < 1e-8] = 1.
        sd *= np.sqrt(x.shape[1])
        save[prefix+"_"+name+"_scale"] = sd
        designs.append(x/sd)
        weighted.append(root*designs[-1][train])
    grams = [a@a.T for a in weighted]
    cross = [x[val]@a.T for x,a in zip(designs, weighted)]
    grid, best = [], {}
    # Eight observed genes receive an independent block scale so 2,048 source
    # features cannot drown them out. Zero explicitly includes the blind model.
    for native in (0., 1.):
        for panel in (0., .1, 1., 10.):
            mult = np.array([1., native, panel])
            k = sum(m*g for m,g in zip(mult, grams))
            cv = sum(m*g for m,g in zip(mult, cross))
            eig, u = np.linalg.eigh(k)
            eig = np.maximum(eig, 0)
            rhs = u.T@wy
            for alpha in base.DIRECT_GRID:
                dual = u@(rhs/(eig[:, None]+alpha))
                delta = (cv@dual + yref[val]-target[val])[:, eligible]
                score = float(wv@np.sqrt(np.mean(delta**2, axis=1)))
                grid.append([native, panel, alpha, score])
                candidates = ("direct0", "direct8") if panel == 0. else ("direct8",)
                for key in candidates:
                    if key not in best or score < best[key][0]:
                        best[key] = (score, mult.copy(), alpha, dual.copy())
    save[prefix+"_validation_grid"] = np.array(grid)
    save[prefix+"_axes"] = axes
    pred = {}
    for key, (_, mult, alpha, dual) in best.items():
        q = yref.copy()
        for name,x,a,m in zip(("source", "native", "panel"), designs, weighted, mult):
            coef = m*(a.T@dual)
            save[prefix+"_"+key+"_"+name+"_coef"] = coef
            if m:
                q += x@coef
        save[prefix+"_"+key+"_block_weight"] = mult
        save[prefix+"_"+key+"_penalty"] = np.array(alpha)
        pred[key] = q
    return pred


def scores(p, support, studies, methods):
    result = {}
    for k, study in enumerate(studies):
        axes = np.flatnonzero(support[k])
        result[str(study)] = {}
        for split in ("train", "val", "test"):
            rows = np.flatnonzero((p["background_id"] == study) & (p["split"] == split))
            group, traj = p["group_id"][rows], p["trajectory_id"][rows]
            _, tag = np.unique(p["schedule"][rows], axis=0, return_inverse=True)
            by_method = {}
            for key in methods:
                y = p["end_rna"][np.ix_(rows, axes)]
                q = p[key+"_rna"][np.ix_(rows, axes)]
                ok = np.isfinite(q).all(axis=1)
                if not ok.any():
                    continue
                e = q[ok]-y[ok]
                w = base.balance(group[ok], traj[ok])
                mse = np.mean(e**2, axis=1)
                within = np.mean(cap.remove_stratum_mean(e, tag[ok], w)**2, axis=1)
                null = float(w@np.mean(cap.remove_stratum_mean(y[ok], tag[ok], w)**2, axis=1))
                units = {}
                for name in np.unique(group[ok]):
                    a = group[ok] == name
                    wp = w[a]/w[a].sum()
                    units[str(name)] = dict(n=int(a.sum()), rmse=float(wp@np.sqrt(mse[a])),
                                            mse=float(wp@mse[a]), within_mse=float(wp@within[a]))
                by_method[key] = dict(n=int(ok.sum()), rmse=float(w@np.sqrt(mse)), mse=float(w@mse),
                                      within_mse=float(w@within), within_r2=1-float(w@within)/null if null>0 else None,
                                      pools=units)
            result[str(study)][split] = by_method
    return result


def main(args, *, panel_indices=None, evaluation_exclude=None):
    parent = json.loads((args.capacity/"summary.json").read_text(encoding="utf8"))
    if (parent["edge_features_hash"] != base.file_hash(args.edges) or
            parent["joint_weights_sha256"] != base.file_hash(args.joint/"weights.npz")):
        raise ValueError("The RNA edge or static calibration differs from the fitted capacity model")
    with np.load(args.capacity/"weights.npz", allow_pickle=False) as f:
        w = {k:f[k] for k in ("studies", "support", "time_unit", "stage_index", "rna_reference", "reader_node_weight",
                               "shared_axes", "predict4_reader_slope", "predict4_reader_bias")}
        field = {k:f["predict4_field_"+k] for k in ("mean", "scale", "bias", "coef")}
    with np.load(args.edges, allow_pickle=False) as edges:
        panel, variance = select_panel(edges, w)
        if panel_indices is not None:
            panel = np.asarray(panel_indices, dtype=int)
            if panel.shape != (8,) or len(np.unique(panel)) != 8 or not np.isin(panel, w["shared_axes"]).all():
                raise ValueError("Expected eight distinct training-supported panel genes")
        edge_split = edges["split"]
        with np.load(args.capacity/"predictions.npz", allow_pickle=False) as f:
            p = {k:f[k] for k in ("first", "last", "feature_names", "group_id", "trajectory_id", "split",
                                   "background_id", "start_hours", "first_hours", "second_hours", "source_id",
                                   "mid_id", "end_id", "donor_window", "source_canonical_donor_id",
                                   "source_donor_id", "source_rna", "end_rna", "direct_rna", "common_rna") if k in f}
            i, j = p["first"], p["last"]
            train = np.flatnonzero(p["split"] == "train")
            val = np.flatnonzero(p["split"] == "val")
            np.testing.assert_array_equal(edge_split[i], p["split"])
            np.testing.assert_array_equal(edge_split[j], p["split"])
            mid = f["predict4_mid_z"]
            training_error = f["predict4_true_mid_z"][train]-mid[train]
            # The previously evaluated full-information restart is isolated from the gain fit.
            for name, key in (("fullrestart_mid_z","predict4_true_mid_z"), ("fullrestart_end_z","predict4_restart_z"),
                              ("fullrestart_rna","predict4_restart_rna"), ("parent_blind","predict4_open_rna")):
                p[name] = f[key]
        # Inference uses precisely these eight midpoint measurements. Native
        # and all-gene RNA supplied to the direct comparator are from the origin.
        measured = edges["source_rna"][np.ix_(j, panel)]
        native = edges["source_z"][i]
    studies, support = w["studies"], w["support"]
    study = np.searchsorted(studies, p["background_id"])
    np.testing.assert_array_equal(studies[study], p["background_id"])
    stage = w["stage_index"]
    n = len(edge_split)
    np.testing.assert_array_equal(stage[n+i], stage[j])
    score_support = support.copy()
    score_support[:, panel] = False
    if evaluation_exclude is not None:
        score_support[:, evaluation_exclude] = False
    ref, slope, bias = w["rna_reference"], w["predict4_reader_slope"], w["predict4_reader_bias"]
    forecast = mid@slope[:, panel]+bias[panel]+ref[np.ix_(stage[j], panel)]
    innovation = measured-forecast
    if not np.isfinite(innovation).all():
        raise ValueError("Missing panel measurement or forecast")
    t = (p["start_hours"]+p["first_hours"])/w["time_unit"][study]
    h = p["second_hours"]/w["time_unit"][study]

    def endpoint(state, rows):
        end = cap.advance(field, state, t[rows], h[rows], study[rows], len(studies), False)
        read = end@slope+bias+ref[stage[n+j[rows]]]
        return end, np.where(support[study[rows]], read, np.nan)

    def weights(rows):
        return base.balance(study[rows], p["group_id"][rows], p["trajectory_id"][rows])

    # Select a single gain strength on validation endpoints (non-panel genes).
    # No validation or test full midpoint is used to fit or select any gain.
    grid = []
    models = []
    for alpha in base.DIRECT_GRID:
        gain = base.ridge(innovation[train], training_error, weights(train), alpha)
        _, future = endpoint(mid[val]+base.apply(gain, innovation[val]), val)
        m = score_support[study[val]]
        err = np.where(m, future-p["end_rna"][val], 0.)
        loss = float(weights(val)@np.sqrt(np.sum(err**2, axis=1)/m.sum(axis=1)))
        grid.append([alpha, loss])
        models.append(gain)
    chosen = int(np.argmin(np.asarray(grid)[:, 1]))
    gain = models[chosen]
    fixed = models[list(base.DIRECT_GRID).index(.1)]
    group, traj = p["group_id"], p["trajectory_id"]
    mean_innovation = np.zeros_like(innovation)
    for a in np.unique(stage[j]):
        take = train[stage[j[train]] == a]
        if not len(take):
            raise ValueError("No training innovation for this midpoint stage")
        mean_innovation[stage[j] == a] = base.balance(group[take], traj[take])@innovation[take]
    donor = p["donor_window"]
    valid = donor >= 0
    if np.any(group[donor[valid]] == group[valid]):
        raise ValueError("Swapped measurements must be from another culture")
    tag = np.column_stack((p["start_hours"], p["first_hours"], p["second_hours"]))
    for v in (tag, study, p["split"]):
        np.testing.assert_array_equal(v[donor[valid]], v[valid])
    swapped_innovation = measured[donor]-forecast
    swapped_innovation[~valid] = np.nan
    p.update(panel_indices=panel, measured_panel=measured, forecast_panel=forecast, stage_innovation=mean_innovation,
             schedule=tag, panel_names=p["feature_names"][panel], score_support=score_support)
    states = dict(blind=mid, update=mid+base.apply(gain, innovation), fixed=mid+base.apply(fixed, innovation),
                  stage=mid+base.apply(gain, mean_innovation), swap=mid+base.apply(gain, swapped_innovation))
    rows = np.arange(len(i))
    for key, state in states.items():
        p[key+"_mid_z"] = state
        p[key+"_end_z"], p[key+"_rna"] = endpoint(state, rows)
    np.testing.assert_allclose(p["blind_rna"], p.pop("parent_blind"), equal_nan=True, atol=1e-11, rtol=1e-11)
    save = dict(panel_indices=panel, panel_names=p["panel_names"], shared_axes=w["shared_axes"],
                shared_training_variance=variance, validation_grid=np.array(grid), selected_penalty=np.array(grid[chosen][0]),
                train_windows=train, validation_windows=val, gain_fit_weight=weights(train), studies=studies,
                score_support=score_support, time_unit=w["time_unit"], rna_reference=ref, stage_index=stage,
                reader_slope=slope, reader_bias=bias)
    base.store(save, "field", field)
    base.store(save, "gain", gain)
    base.store(save, "fixed", fixed)
    for key in ("direct0", "direct8"):
        p[key+"_rna"] = np.full_like(p["end_rna"], np.nan)
    for a in range(len(studies)):
        rr = np.flatnonzero(study == a)
        axes = np.flatnonzero(support[a])
        ix = np.ix_(rr, axes)
        pp = direct_fit([p["source_rna"][ix], native[rr], measured[rr]], p["end_rna"][ix], axes, tag[rr],
                        p["split"][rr], group[rr], traj[rr], score_support[a, axes], save, f"direct_s{a}")
        for key, value in pp.items():
            p[key+"_rna"][ix] = value
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/"predictions.npz", **p)
    np.savez_compressed(args.out/"weights.npz", **save)
    summary = dict(edge_sha256=parent["edge_features_hash"], parent_hash=parent["parent_hash"],
                   capacity_weights_sha256=base.file_hash(args.capacity/"weights.npz"),
                   capacity_predictions_sha256=base.file_hash(args.capacity/"predictions.npz"),
                   panel=p["panel_names"].tolist(), panel_indices=panel.tolist(), panel_variance=variance[
                       np.searchsorted(w["shared_axes"], panel)].tolist(),
                   training_shared_genes=len(variance), validation_grid=grid, selected_penalty=grid[chosen][0],
                   fixed_penalty=.1, scored_genes={str(s):int(m.sum()) for s,m in zip(studies, score_support)},
                   direct_selection={str(s):{k:dict(penalty=float(save[f"direct_s{a}_{k}_penalty"]),
                                      block_weights=save[f"direct_s{a}_{k}_block_weight"].tolist())
                                    for k in ("direct0","direct8")} for a,s in enumerate(studies)},
                   scope="Development on previously examined culture splits; observed units are donor-culture population snapshots.",
                   by_study=scores(p, score_support, studies,
                                   ("blind","stage","swap","fixed","update","fullrestart","direct","direct0","direct8","common")))
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("edges", "joint", "capacity", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    main(parser.parse_args())
