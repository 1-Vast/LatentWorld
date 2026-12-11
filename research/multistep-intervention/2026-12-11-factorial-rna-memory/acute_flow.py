"""Paired leg RNA in GSE120862. One hour of exercise, then shared recovery for four hours."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from trajectory import direct, propagate


def registry(unit, history, action, stage):
    names = np.unique(unit)
    idx = np.empty((len(names), 2, 2, 3), int)
    for i, h, a, t in np.ndindex(idx.shape):
        row = np.flatnonzero((unit == names[i]) & (history == h) & (action == a) & (stage == t))
        if len(row) != 1:
            raise ValueError(f"Missing or duplicate RNA library: {names[i]}, {h}, {a}, {t}")
        idx[i,h,a,t] = row.item()
    if len(names) != 7 or idx.size != len(unit):
        raise ValueError("GSE120862 registration expected 7 donors and 84 samples")
    return names, idx


def contraction(x, y):
    """Weighted paired Procrustes, determinant +1, followed by optimal bounded retention."""
    xx, yy = x.reshape(-1, 3), y.reshape(-1, 3)
    u, _, v = np.linalg.svd(yy.T @ xx)
    u[:, -1] *= np.linalg.det(u @ v)
    rotation = u @ v
    power = np.sum(xx**2)
    rho = np.clip(np.sum((xx @ rotation.T) * yy) / power, .02, 1.) if power > 1e-16 else 1.
    axis = Rotation.from_matrix(rotation).as_rotvec()
    a, b, c = axis
    return np.log(rho) * np.eye(3) + np.array([[0., -c, b], [c, 0., -a], [-b, a, 0.]])


def generator(linear, origin, target, duration):
    aux = np.zeros((6, 6))
    aux[:3, :3], aux[:3, 3:] = linear, np.eye(3)
    integral = expm(aux)[:3, 3:]
    g = np.zeros((4, 4))
    g[:3, :3] = linear
    g[:3, 3] = np.linalg.solve(integral, target - expm(linear) @ origin)
    return g / duration


def interaction(x):
    # Final three axes: history, local action, features.
    return (x[..., 1, 1, :] - x[..., 1, 0, :]) - (x[..., 0, 1, :] - x[..., 0, 0, :])


def fit(train):
    n = len(train)
    good = np.isfinite(train).all(axis=(0,1,2,3)) & (train[:,0,:,0].mean(axis=(0,1)) > np.log(2))
    genes = np.flatnonzero(good)
    if len(genes) <= 18:
        raise ValueError("Insufficient training-derived scoring support")
    y = train[..., genes]
    mean = y.mean(axis=0)
    initial = y[:,:,:,0].mean(axis=2)
    # Both models get the same decoder. Six units or five units calibrate each outer fold.
    profiles = np.concatenate((initial.mean(0), mean[:,: ,1:].reshape(8, -1)))
    center = profiles.mean(0)
    basis = np.linalg.svd(profiles - center, full_matrices=False)[2][:3].T
    z0 = (initial - center) @ basis
    z1, z4 = ((y[:,:,:,t] - center) @ basis for t in (1, 2))
    variability = y[:,:,:,1].reshape(n*4, -1).var(0)
    mark = np.argsort(-variability, kind="stable")[:15]
    w = dict(genes=genes, marker=mark, score=np.setdiff1d(np.arange(len(genes)), mark),
             center=center, basis=basis, mean=mean, marker_train_variance=variability)
    for budget in (7, 15):
        obs = basis[mark[:budget]]
        gram = obs.T @ obs
        w[f"gain{budget}"] = np.linalg.solve(gram + max(np.trace(gram)/3, 1e-12)*np.eye(3), obs.T).T
    for weight in (1, 4):
        x, y4 = z1 - z1.mean((0,1,2)), z4 - z4.mean((0,1,2))
        # Four-arm residual energy includes J^2/4 where J is the UNscaled double difference.
        # Appending sqrt((w-1)/4) times each subject's double difference gives exactly weight w.
        scale = np.sqrt((weight - 1) / 4)
        linear = contraction(np.vstack((x.reshape(-1,3), scale * interaction(z1))),
                             np.vstack((y4.reshape(-1,3), scale * interaction(z4))))
        recover = generator(linear, z1.mean((0,1,2)), z4.mean((0,1,2)), 3.)
        w[f"recover{weight}"] = recover
        # The unmeasured exercise-end boundary is inferred only from training 1 h RNA.
        inferred = propagate(z1, expm(-recover))
        controlled = np.empty((2,2,4,4))
        for a in (0, 1):
            target = inferred[:,:,a]
            lin_act = contraction(z0 - z0.mean(0), target - target.mean(0))
            for h in (0, 1):
                controlled[h,a] = generator(lin_act, z0[:,h].mean(0), target[:,h].mean(0), 1.)
        w[f"controlled{weight}"] = controlled
    return w


def forward(train, start_two_histories, observations, w, saved):
    center, basis, markers = w["center"], w["basis"], w["marker"]
    n = len(start_two_histories)
    z0 = (start_two_histories - center) @ basis
    saved["z0"] = z0
    outputs = {}
    for weight in (1, 4):
        rec = w[f"recover{weight}"]
        cut = np.empty((n,2,2,3))
        for h, a in np.ndindex(2,2):
            z_stop = propagate(z0[:,h], expm(w[f"controlled{weight}"][h,a]))
            cut[:,h,a] = propagate(z_stop, expm(rec))
        states = {"open": cut}
        if n == 2:
            states["swap_delta"] = z0[:,:,None,:] + (cut - z0[:,:,None,:])[::-1]
        for k in (7, 15):
            forecast = center[markers[:k]] + cut @ basis[markers[:k]].T
            for swap in ([False, True] if n == 2 else [False]):
                measured = observations[::-1] if swap else observations
                name = ("swap_obs" if swap else "obs") + str(k)
                innovation = np.where(np.isfinite(measured[...,:k]), measured[...,:k] - forecast, 0.)
                states[name] = cut + innovation @ w[f"gain{k}"]
        for key, state in states.items():
            end = propagate(state, expm(3 * rec))
            np.testing.assert_allclose(end, propagate(propagate(state, expm(rec)), expm(2 * rec)),
                                       rtol=1e-8, atol=1e-9)
            method = f"flow{weight}_{key}"
            saved["z_" + method] = np.stack((state, end), axis=3)
            outputs[method] = center + saved["z_" + method] @ basis.T

    # Direct models get the same bilateral start per history, known action and optionally cut markers.
    # Stacking the two previous biopsies separately would reveal extra leg information.
    direct_train = train.reshape(len(train), 4, 3, -1).copy()
    direct_train[:,:,0] = np.repeat(train[:,:,:,0].mean(2), 2, axis=1)
    starts = np.repeat(start_two_histories, 2, axis=1)
    obs = observations.reshape(n,4,15)
    obs = np.where(np.isfinite(obs), obs, direct_train[:,:,1].mean(0)[:,markers])
    template = direct_train.mean(0)[:,1:]
    outputs["template"] = np.broadcast_to(template.reshape(1,2,2,2,-1), (n,2,2,2,template.shape[-1]))
    outputs["template_plus_start"] = outputs["template"] + (
        start_two_histories - direct_train.mean(0)[::2,0])[:,:,None,None,:]
    for k in (0,7,15):
        for swap in ([False, True] if n == 2 and k else [False]):
            incoming = obs[::-1] if swap else obs
            tag = ("swap" if swap else "") + str(k)
            # The pooled version has history-action specific intercepts and shared individual slopes.
            # Per-path slopes can also predict subject-specific action responses from start RNA alone.
            for split, label in ((False, "direct"), (True, "path_direct")):
                pieces = []
                for j in range(4 if split else 1):
                    arm = slice(j, j+1) if split else slice(None)
                    params = {}
                    pieces.append(direct(direct_train[:,arm], starts[:,arm], incoming[:,arm],
                                         markers, params, k, pooled=False))
                    if not swap:
                        for key, value in params.items():
                            saved[f"{label}_p{j}_" + key] = value
                outputs[label + "_" + tag] = np.concatenate(pieces, axis=1).reshape(n,2,2,2,-1)
    return outputs


def risks(truth, pred, base):
    one, four = ((pred[:,: ,t] - truth[:,: ,t]) for t in (0,1))
    after = four - one
    # The same measured bilateral origin cancels in this matched early-change RMSE.
    early = (pred[:,:,1] - base[:,None]) - (truth[:,:,1] - base[:,None])
    contrast1, contrast4 = interaction(one), interaction(four)
    values = dict(cut=one, endpoint=four, early_to4=early, cut_to4=after,
                  exercised_minus_rest_at4=four[:,1]-four[:,0], interaction_at1=contrast1,
                  interaction_at4=contrast4, interaction_cut_to4=contrast4-contrast1,
                  exercised_minus_rest_untrained4=four[0,1]-four[0,0],
                  exercised_minus_rest_trained4=four[1,1]-four[1,0])
    return {k: float(np.mean(value**2)) for k, value in values.items()}


def main(panel, out, verify_only):
    with np.load(panel, allow_pickle=False) as raw:
        names, idx = registry(raw["unit"].astype(str), raw["history"], raw["action"], raw["stage"])
        genes, all_rna = raw["gene"].astype(str), raw["expression"]
    if all_rna.shape != (idx.size, len(genes)) or len(set(genes)) != len(genes):
        raise ValueError("Bad gene or sample axis")
    out.mkdir(parents=True, exist_ok=True)
    if verify_only:
        verify(out, names, idx, all_rna)
        return
    rows = []
    for n in (1,2):
        for i, held in enumerate(combinations(range(len(names)), n)):
            te = list(held)
            tr = sorted(set(range(len(names))) - set(te))
            train = np.asarray(all_rna[idx[tr]], float)
            w = fit(train)
            gg, markers, score = w["genes"], w["marker"], w["score"]
            # Select only authorized stage-0 and stage-1 columns on held donors before prediction.
            leg_baseline = np.asarray(all_rna[np.ix_(idx[te,:,:,0].ravel(), gg)], float).reshape(n,2,2,-1)
            early = np.where(np.isfinite(leg_baseline), leg_baseline, w["mean"][:,:,0]).mean(2)
            measured = np.asarray(all_rna[np.ix_(idx[te,:,:,1].ravel(), gg[markers])], float).reshape(n,2,2,-1)
            saved = dict(**w, train=idx[tr], test=idx[te], train_unit=names[tr], test_unit=names[te],
                         gene=genes[gg], observed_marker=measured, early=early, baseline_observed=np.isfinite(leg_baseline),
                         score_gene=genes[gg[score]])
            forecasts = forward(train[...,gg], early, measured, w, saved)
            truth = np.asarray(all_rna[idx[te,:,:,1:]][..., gg], float)
            available = np.isfinite(truth[...,score]).all(axis=(1,2,3))
            if not available.any(axis=1).all():
                raise ValueError("A donor has no complete test outcomes on the fixed training scoring set")
            saved["observed_score"] = available
            for method, pred in forecasts.items():
                saved["pred_" + method] = pred.astype(np.float32)
                for j, unit in enumerate(names[te]):
                    measured_score = score[available[j]]
                    loss = risks(truth[j][...,measured_score], pred[j][...,measured_score], early[j][...,measured_score])
                    rows.extend((n,i,unit,method,m,v) for m,v in loss.items())
            np.savez_compressed(out / f"held{n}_fold{i}.npz", **saved, truth=truth)
    with (out / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("n_held","fold","unit","method","metric","mse"))
        writer.writerows(rows)
    grouped = {}
    for n, _, u, method, metric, mse in rows:
        grouped.setdefault((n,method,metric), {}).setdefault(u, []).append(mse)
    macro = {}
    donor_contrasts = {}
    for (n,method,metric), units in grouped.items():
        macro.setdefault(f"held{n}", {}).setdefault(method,{})[metric] = float(
            np.sqrt(np.mean([np.mean(x) for x in units.values()])))
        if n == 2 and "swap" in method:
            own = method.replace("_swap_delta","_open").replace("swap_obs","obs").replace("_swap","_")
            donor = {u:float(np.mean(np.asarray(v) - grouped[n,own,metric][u])) for u,v in units.items()}
            donor_contrasts.setdefault(own,{})[metric] = dict(by_donor=donor, mean=float(np.mean(list(donor.values()))))
    info = dict(donors=names.tolist(), macro_rmse=macro, donor_swap_minus_own_mse=donor_contrasts,
                durations_hours=[1,1,3], origin="Within each donor/training history, mean of both pre-exercise legs.",
                interpretation="Other leg experiences systemic exposure. History is before/after training in a fixed "
                               "order. Exercise-end state is inferred. Recovery is a shared field for both legs. "
                               "Early-to-4h error equals endpoint error given a shared measured starting value. "
                               "The 1h-stage sum of individual factorial contrasts is upweighted only in flow4's "
                               "training loss; an unrolled affine direct map can express the same fixed schedule.")
    (out/"summary.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n", encoding="utf8")


def verify(out, names, idx, all_rna):
    with (out/"scores.csv").open(newline="") as f:
        ledger = {(int(r["n_held"]), int(r["fold"]), r["unit"], r["method"], r["metric"]): float(r["mse"])
                  for r in csv.DictReader(f)}
    checked = matched = 0
    for n in (1,2):
        for i, hold in enumerate(combinations(range(len(names)), n)):
            te = list(hold)
            tr = sorted(set(range(len(names))) - set(te))
            with np.load(out/f"held{n}_fold{i}.npz", allow_pickle=False) as f:
                np.testing.assert_array_equal(f["train"], idx[tr])
                np.testing.assert_array_equal(f["test"], idx[te])
                train = np.asarray(all_rna[idx[tr]], float)
                eligible = np.isfinite(train).all(axis=(0,1,2,3)) & (train[:,0,:,0].mean((0,1)) > np.log(2.))
                gg = np.flatnonzero(eligible)
                np.testing.assert_array_equal(gg, f["genes"])
                m = np.argsort(-train[:,:,:,1][...,gg].reshape(-1,len(gg)).var(0),kind="stable")[:15]
                np.testing.assert_array_equal(m, f["marker"])
                raw = all_rna[idx[te]][...,gg]
                truth = raw[:,:,:,1:]
                origin = np.where(np.isfinite(raw[:,:,:,0]), raw[:,:,:,0], train[:,:,:,0][...,gg].mean(0)).mean(2)
                marks = raw[:,:,:,1][...,m]
                np.testing.assert_allclose(f["early"], origin)
                np.testing.assert_allclose(f["observed_marker"], marks)
                np.testing.assert_allclose(f["truth"], truth)
                center,basis = f["center"],f["basis"]
                z0 = (origin-center) @ basis
                np.testing.assert_allclose(f["z0"], z0)
                score = np.setdiff1d(np.arange(len(gg)),m)
                np.testing.assert_array_equal(f["score"], score)
                valid = np.isfinite(truth[...,score]).all((1,2,3))
                np.testing.assert_array_equal(valid, f["observed_score"])
                for weight in (1,4):
                    rc = f[f"recover{weight}"]
                    cut = np.empty((n,2,2,3))
                    for h,a in np.ndindex(2,2):
                        route = expm(rc) @ expm(f[f"controlled{weight}"][h,a])
                        cut[:,h,a] = propagate(z0[:,h], route)
                    states = {"open":cut}
                    if n == 2:
                        states["swap_delta"] = z0[:,:,None] + (cut-z0[:,:,None])[::-1]
                    for k in (7,15):
                        forecast = center[m[:k]] + cut @ basis[m[:k]].T
                        for swap in ([False,True] if n==2 else [False]):
                            measure = (marks[::-1] if swap else marks)[...,:k]
                            innovation = np.where(np.isfinite(measure), measure-forecast, 0.)
                            states[("swap_obs" if swap else "obs")+str(k)] = cut + innovation @ f[f"gain{k}"]
                    for tag,state in states.items():
                        key = f"flow{weight}_{tag}"
                        end = propagate(propagate(state,expm(1.25*rc)),expm(1.75*rc))
                        both = np.stack((state,end),axis=3)
                        np.testing.assert_allclose(f["z_"+key],both,atol=1e-8,rtol=1e-7)
                        np.testing.assert_allclose(f["pred_"+key],center+both@basis.T,atol=1e-6,rtol=1e-6)
                        checked += 1
                for key in [key for key in f.files if key.startswith("pred_")]:
                    pred = f[key].astype(float)
                    for j, name in enumerate(names[te]):
                        inds = score[valid[j]]
                        values = risks(truth[j][...,inds], pred[j][...,inds], origin[j][...,inds])
                        for metric,v in values.items():
                            np.testing.assert_allclose(ledger[n,i,name,key[5:],metric],v,atol=3e-7,rtol=3e-5)
                            matched += 1
    if matched != len(ledger):
        raise ValueError("Archived score coverage mismatch")
    report = dict(flow_paths=checked, matched_score_rows=matched, registered_donors=names.tolist(),
                  scope="Archived training/test registers, feature and assay masks, shared bilateral starts, "
                        "recovery-only propagation from 1 h and donor swaps. No refitting.")
    (out/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    main(**vars(args))
