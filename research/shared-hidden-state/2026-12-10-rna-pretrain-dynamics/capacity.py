"""Compare static and future-oriented coordinates in the same eight-dimensional RNA population flow."""
import argparse
import json
from pathlib import Path

import numpy as np

import rna_flow as base


ARMS = ("static8", "predict4", "hold4", "variance4")
RIDGE = .1


def stage_reference(x, stage, train, pool, trajectory, node_id, nstage):
    # Split the weight of a measured node when it appears on two adjacent edges.
    ref = np.empty((nstage, x.shape[1]))
    for k in range(nstage):
        rows = np.flatnonzero(train & (stage == k))
        if not len(rows):
            raise ValueError(f"Stage {k} has no training observations")
        w = base.balance(pool[rows], trajectory[rows], node_id[rows])
        ref[k] = w @ x[rows]
    return ref


def remove_stratum_mean(x, strata, weights):
    out = x.copy()
    for k in np.unique(strata):
        rows = strata == k
        out[rows] -= (weights[rows]/weights[rows].sum()) @ x[rows]
    return out


def future_basis(rna, stat, g, trajectory, stage, study, source, target, horizon, save):
    strata = np.column_stack((study[source], stage[source], stage[target], horizon))
    _, task = np.unique(strata, axis=0, return_inverse=True)
    w = base.balance(study[source], horizon, g[source], trajectory[source], task)
    # Remove the same source information already represented by the retained static four.
    # Use only source rows from the training pairs for this partial regression.
    x = remove_stratum_mean(rna[source], task, w)
    s = remove_stratum_mean(stat[source, :4], task, w)
    y = remove_stratum_mean(rna[target], task, w)
    ws = np.sqrt(w)[:, None]
    partial = np.linalg.lstsq(ws*s, ws*x, rcond=1e-8)[0]
    x -= s @ partial
    energy = float(np.sum(w[:, None]*x**2))
    if energy <= 0:
        raise ValueError("RNA has no source variation after removing four static coordinates")
    # Normalizing total source energy makes the fixed ridge dimensionless.
    u, singular, vt = np.linalg.svd(ws*x/np.sqrt(energy), full_matrices=False)
    inv = 1/np.sqrt(singular**2+RIDGE)
    whitened_cross = (singular*inv)[:, None] * (u.T @ (ws*y))
    left, strengths, _ = np.linalg.svd(whitened_cross, full_matrices=False)
    if len(strengths) < 4 or strengths[3] <= 1e-12:
        raise ValueError("Future RNA does not identify four predictive source directions")
    rrr = (vt.T*inv) @ left[:, :4]
    pca = vt[:4].T
    save.update(pair_source=source, pair_target=target, pair_horizon=horizon, pair_weight=w,
                pair_task=task, partial_static=partial, source_energy=np.array(energy),
                source_singular=singular, future_singular=strengths, rrr_basis=rrr, variance_basis=pca)
    measured = (rna-stat[:, :4]@partial)/np.sqrt(energy)
    coords = {}
    for name, basis in (("predict4", rrr), ("variance4", pca)):
        value = measured@basis
        training = (x/np.sqrt(energy)) @ basis
        scale = np.sqrt(w@(training**2))
        if np.min(scale) < 1e-10:
            raise ValueError(f"Degenerate RNA coordinate in {name}")
        save[name+"_rna_scale"] = scale
        coords[name] = np.column_stack((stat[:, :4], value/scale))
    return coords


def field_input(z, time, study, nstudy):
    clock = np.log1p(time)
    return np.column_stack((z, clock, clock**2, *(study == a for a in range(1, nstudy))))


def fit_field(z0, z1, time, hours, study, nstudy, rows, w):
    delta = z1[rows]-z0[rows]
    h = hours[rows]
    x = np.vstack([field_input(z0[rows]+u*delta, time[rows]+u*h, study[rows], nstudy) for u in base.U])
    return base.ridge(x, np.tile(delta/h[:, None], (len(base.U), 1)),
                      np.concatenate([q*w*h**2 for q in base.QUAD]), RIDGE)


def advance(field, z, time, hours, study, nstudy, hold):
    def speed(state, t):
        v = base.apply(field, field_input(state, t, study, nstudy))
        if hold:
            v[:, 4:] = 0.
        return v

    step = hours[:, None]/4
    for k in range(4):
        t = time + k*hours/4
        half = z + .5*step*speed(z, t)
        z = z + step*speed(half, t+hours/8)
    return z


def fit_reader(z, y, study, support, train, w):
    # Each gene shares one residual-state slope across all studies that measure it.
    # The schedule mean is added externally on each read, using training references.
    slope = np.zeros((z.shape[1], y.shape[1]))
    bias = np.zeros(y.shape[1])
    for pattern in np.unique(support.T, axis=0):
        if not pattern.any():
            continue
        genes = np.flatnonzero((support.T == pattern).all(axis=1))
        rows = np.flatnonzero(train & pattern[study])
        model = base.ridge(z[rows], y[np.ix_(rows, genes)], w[rows], RIDGE)
        slope[:, genes] = model["coef"]/model["scale"][:, None]
        bias[genes] = model["bias"]-model["mean"]@slope[:, genes]
    return slope, bias


def record_paths(name, z, field, reader, p, save, n, time, hours, study, support, stage, rna_ref):
    i, j, donor = (p[k] for k in ("first", "last", "donor_window"))
    def run(z0, ids):
        return advance(field, z0, time[ids], hours[ids], study[ids], len(support), name == "hold4")

    def read(state, nodes):
        y = state@reader[0]+reader[1]+rna_ref[stage[nodes]]
        return np.where(support[study[nodes % n]], y, np.nan)

    origin, true_mid = z[i], z[j]
    mid = run(origin, i)
    wrong = origin+(mid[donor]-origin[donor])
    wrong[donor < 0] = np.nan
    wrong_full = mid[donor].copy()
    wrong_full[donor < 0] = np.nan
    vals = dict(source_z=origin, mid_z=mid, true_mid_z=true_mid, true_end_z=z[n+j],
                mid_rna=read(mid, n+i), swap_mid_z=wrong)
    for path, current in (("open", mid), ("swap", wrong), ("whole_swap", wrong_full),
                          ("skip", origin), ("restart", true_mid)):
        end = run(current, j)
        vals[path+"_z"] = end
        vals[path+"_rna"] = read(end, n+j)
    vals["end_z"] = vals["open_z"]
    if name == "hold4":
        np.testing.assert_array_equal(mid[:, 4:], origin[:, 4:])
        np.testing.assert_array_equal(vals["end_z"][:, 4:], origin[:, 4:])
    base.store(p, name, vals)
    base.store(save, name+"_field", field)
    save[name+"_reader_slope"], save[name+"_reader_bias"] = reader


def scores(p, support, studies):
    result = {}
    keys = ["source_rna", "common_rna", "direct_rna"]
    keys += [arm+"_"+path+"_rna" for arm in ARMS for path in ("mid", "open", "swap", "whole_swap", "skip", "restart")]
    for a, study in enumerate(studies):
        axes = np.flatnonzero(support[a])
        result[str(study)] = {}
        for split in ("train", "val", "test"):
            ix = np.flatnonzero((p["background_id"] == study) & (p["split"] == split))
            if not len(ix):
                continue
            group = p["group_id"][ix]
            schedule = np.column_stack([p[k][ix] for k in ("start_hours", "first_hours", "second_hours")])
            _, tag = np.unique(schedule, axis=0, return_inverse=True)
            metrics = {}
            for key in keys:
                target = "mid_rna" if key.endswith("_mid_rna") else "end_rna"
                y = p[target][np.ix_(ix, axes)]
                q = p[key][np.ix_(ix, axes)]
                ok = np.isfinite(q).all(axis=1)
                if not ok.any():
                    continue
                w = base.balance(group[ok], p["trajectory_id"][ix[ok]])
                e = q[ok]-y[ok]
                cent_e = remove_stratum_mean(e, tag[ok], w)
                cent_y = remove_stratum_mean(y[ok], tag[ok], w)
                err = np.mean(e**2, axis=1)
                within = np.mean(cent_e**2, axis=1)
                null = float(w @ np.mean(cent_y**2, axis=1))
                by = {}
                for culture in np.unique(group[ok]):
                    k = group[ok] == culture
                    wp = w[k]/w[k].sum()
                    by[str(culture)] = dict(rmse=float(wp@np.sqrt(err[k])), mse=float(wp@err[k]),
                                            within_mse=float(wp@within[k]), n=int(k.sum()))
                metrics[key] = dict(rmse=float(w@np.sqrt(err)), mse=float(w@err), within_mse=float(w@within),
                                    within_null_mse=null, within_r2=1-float(w@within)/null if null>0 else None,
                                    pools=by, rows=int(ok.sum()))
            result[str(study)][split] = metrics
    return result


def main(args):
    with np.load(args.edges, allow_pickle=False) as archive:
        d = {k: archive[k] for k in archive.files}
    joint = json.loads((args.joint/"summary.json").read_text(encoding="utf8"))
    if joint["edge_features_hash"] != base.file_hash(args.edges):
        raise ValueError("The frozen joint calibration belongs to another temporal archive")
    with np.load(args.joint/"weights.npz", allow_pickle=False) as f:
        save = {k:f[k] for k in ("studies", "time_unit", "support", "static_mean", "static_scale", "static_pca", "pc_sd")}
    with np.load(args.joint/"predictions.npz", allow_pickle=False) as f:
        p = {k:f[k] for k in ("first", "last", "donor_window", "source_id", "mid_id", "end_id", "feature_names",
                               "group_id", "trajectory_id", "split", "background_id", "start_hours", "first_hours",
                               "second_hours", "source_rna", "mid_rna", "end_rna", "common_rna", "direct_rna",
                               "source_canonical_donor_id", "source_donor_id") if k in f}
    n = len(d["split"])
    i, j = p["first"], p["last"]
    np.testing.assert_array_equal(d["target_id"][i], d["source_id"][j])
    np.testing.assert_array_equal(d["source_id"][i], p["source_id"])
    np.testing.assert_array_equal(d["target_id"][j], p["end_id"])
    np.testing.assert_array_equal(d["split"][i], d["split"][j])
    np.testing.assert_array_equal(d["trajectory_id"][i], d["trajectory_id"][j])
    np.testing.assert_array_equal(d["group_id"][i], d["group_id"][j])
    if "source_canonical_donor_id" in d:
        np.testing.assert_array_equal(d["source_canonical_donor_id"], d["target_canonical_donor_id"])
    np.testing.assert_array_equal(d["feature_names"], p["feature_names"])
    studies, study = np.unique(d["background_id"], return_inverse=True)
    support = save["support"]
    np.testing.assert_array_equal(studies, save["studies"])
    shared = np.flatnonzero(support.all(axis=0))
    train = d["split"] == "train"
    edge = np.flatnonzero(train)
    first, last = i[train[i]], j[train[i]]
    t = d["source_time_hours"].astype(float)
    h = d["elapsed_hours"].astype(float)
    np.testing.assert_allclose(t[i]+h[i], t[j], rtol=0, atol=1e-5)
    node_study = np.tile(study, 2)
    group, traj = (np.tile(d[k], 2) for k in ("group_id", "trajectory_id"))
    node_id = np.r_[d["source_id"], d["target_id"]]
    stage_keys, stage = np.unique(np.column_stack((node_study, np.r_[t, t+h])), axis=0, return_inverse=True)
    node_train = np.tile(train, 2)
    native = np.vstack((d["source_z"], d["target_z"]))
    static = ((native-save["static_mean"])/save["static_scale"]) @ save["static_pca"]/save["pc_sd"]
    # Unmeasured genes are excluded by support in every reader fit and score.
    observed = np.vstack((d["source_rna"], d["target_rna"]))
    if not np.isfinite(observed[support[node_study]]).all():
        raise ValueError("Held-out population missing a training-supported gene")
    raw = np.where(support[node_study], observed, 0.)
    stat_ref, rna_ref = [stage_reference(x, stage, node_train, group, traj, node_id, len(stage_keys))
                         for x in (static, raw)]
    stat = static-stat_ref[stage]
    y = raw-rna_ref[stage]
    src, tar = np.r_[edge, first], n+np.r_[edge, last]
    horizon = np.r_[np.ones(len(edge), int), np.full(len(first), 2, int)]
    assert node_train[src].all() and node_train[tar].all()
    np.testing.assert_array_equal(traj[src], traj[tar])
    save.update(shared_axes=shared, stage_keys=stage_keys, stage_index=stage,
                static_reference=stat_ref, rna_reference=rna_ref, ridge=np.array(RIDGE), train_edges=edge)
    coords = future_basis(y[:, shared], stat, group, traj, stage, node_study, src, tar, horizon, save)
    coords["static8"] = stat
    coords["hold4"] = coords["predict4"]
    node_w = np.zeros(2*n)
    node_w[node_train] = base.balance(node_study[node_train], group[node_train], traj[node_train], node_id[node_train])
    we = base.balance(study[edge], group[edge], traj[edge])
    time, hours = t/save["time_unit"][study], h/save["time_unit"][study]
    save.update(reader_node_weight=node_w, field_edge_weight=we)
    fits = {}
    for arm in ARMS:
        z = coords[arm]
        if arm != "hold4":
            fits[arm] = (fit_field(z[:n], z[n:], time, hours, study, len(studies), edge, we),
                         fit_reader(z, y, node_study, support, node_train, node_w))
        field, reader = fits["predict4" if arm == "hold4" else arm]
        record_paths(arm, z, field, reader, p, save, n, time, hours, study, support, stage, rna_ref)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/"weights.npz", **save)
    np.savez_compressed(args.out/"predictions.npz", **p)
    summary = dict(parent_hash=joint["parent_hash"], edge_features_hash=joint["edge_features_hash"],
                   joint_weights_sha256=base.file_hash(args.joint/"weights.npz"),
                   joint_predictions_sha256=base.file_hash(args.joint/"predictions.npz"),
                   rank=8, ridge=RIDGE, common_measured_genes=len(shared), training_one_step=len(edge),
                   training_two_step=len(first), arms=list(ARMS), rk2_steps=4, gl_nodes=3,
                   estimand="Two successive observed population transitions. Previously analyzed held cultures.",
                   within="Prediction and observation each centered within split, study and H2 schedule only for scoring; pools balanced.",
                   reference="For all arms, training study-stage mean RNA plus a common linear residual-state reader.",
                   by_study=scores(p, support, studies))
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("edges", "joint", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    main(parser.parse_args())
