"""Analyze group-specific RNA residuals using the frozen LW-MCLT-001 inputs."""

import argparse
import csv
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import brentq


def write(path, items):
    path.write_text(json.dumps(items, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def residual_terms(target, common, prediction, mask):
    truth = np.where(mask, target - common, 0)
    correction = np.where(mask, prediction - common, 0)
    size = mask.sum(1)
    return np.column_stack(((truth**2).sum(1), (truth*correction).sum(1), (correction**2).sum(1))) / size[:, None]


def average(terms, groups):
    return np.average(terms, axis=0, weights=probe.weights(groups))


def describe(terms):
    c, a, b = terms
    rmse_common = np.sqrt(c)
    rmse_model = np.sqrt(max(0, c - 2*a + b))
    return dict(common_mse=float(c), alignment=float(a), correction_mse=float(b), excess_mse=float(b-2*a),
                relative_rmse_change=float(rmse_model/rmse_common-1), rmse=float(rmse_model),
                common_rmse=float(rmse_common), cosine=float(a/np.sqrt(b*c)) if b*c > 0 else None,
                alpha_oracle_descriptive=float(a/b) if b else None)


def breakdown(terms, roles, groups, study, matched):
    result = {}
    for role in sorted(set(roles)):
        selection = (roles == role) & matched
        if not selection.any():
            continue
        result[role] = {}
        for name in ("all", "Cuomo", "Jerber"):
            s = selection & ((study == name) if name != "all" else True)
            if s.any():
                result[role][name] = dict(edges=int(s.sum()), cultures=len(set(groups[s,0])), **describe(average(terms[s], groups[s])))
    return result


def baseline_replay(prior, manifest):
    result = {}
    by_seed = []
    reference = {}
    edge_lookup = {r["edge_index"]: r for r in manifest["edges"]}
    for label in ("development-final", "historical-7", "historical-17", "historical-29"):
        folder = prior / "evidence" / label
        path = folder / "predictions.npz"
        expected = json.loads((folder/"verify.json").read_text())["npz_sha256"]
        assert prepare.digest(path) == expected, label
        with np.load(path, allow_pickle=False) as p:
            edge, role, matched = p["edge"], p["role"], p["matched"]
            culture, trajectory = p["culture"], p["trajectory"]
            groups = np.column_stack((culture, trajectory))
            study = np.array([edge_lookup[int(i)]["background_id"] for i in edge])
            terms = residual_terms(p["target"].astype(float), p["R1b_T1"].astype(float), p["R1b_S4"].astype(float), p["mask"])
            result[label] = breakdown(terms, role, groups, study, matched & (role != "fit"))
            scores = json.loads((folder/"scores.json").read_text())["results"]["R1b"]
            for split, value in result[label].items():
                assert abs(value["all"]["rmse"] - scores[split]["metrics"]["S4"]["delta_rmse"]) < 2e-7
            if label.startswith("historical"):
                mask = (role == "historical_dev") & matched
                by_seed.append((edge[mask], terms[mask], groups[mask], study[mask]))
            if label == "historical-7":
                reference = dict(ids=edge, role=role, matched=matched, swaps=p["current_swap"],
                                 source=p["source"], target=p["target"], mask=p["mask"])
    ids, _, groups, study = by_seed[0]
    assert all(np.array_equal(data[0], ids) for data in by_seed)
    terms = np.mean([data[1] for data in by_seed], axis=0)
    result["historical_seed_averaged_mse"] = breakdown(terms, np.full(len(ids),"historical_dev"), groups,
                                                      study, np.ones(len(ids),bool))["historical_dev"]
    result["historical_cultures"] = {g: describe(average(terms[groups[:,0] == g], groups[groups[:,0] == g]))
                                     for g in sorted(set(groups[:,0]))}
    return result, reference


def weighted_ridge(x, y, w, target_df):
    # Intercept and schedule means are handled separately by the train-side strata.
    scale = np.sqrt(np.average(x**2, axis=0, weights=w))
    scale[scale < 1e-8] = 1
    w = w / w.sum()
    design = x / scale
    z = design * np.sqrt(w[:,None])
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    squared = s**2
    rank = int((s > s[0]*1e-9).sum())
    if rank <= target_df:
        return None
    alpha = brentq(lambda a: np.sum(squared/(squared+a)) - target_df, 1e-13, max(1.,squared.max())*1e4)
    equation = vt.T @ ((s/(squared+alpha))[:,None] * (u.T @ (y*np.sqrt(w[:,None]))))
    return equation / scale[:, None], float(alpha), rank, float(np.sum(squared/(squared+alpha)))


def feature_sets(embedded, pids):
    encoder = probe.fit_set_features(embedded, 7)
    means, diag, full, sets = [], [], [], []
    for pid in pids:
        z = embedded[pid]
        mean = z.mean(0)
        cov = (z - mean).T @ (z - mean) / max(1, len(z) - 1)
        il, jl = np.tril_indices(z.shape[1])
        means.append(mean)
        diag.append(np.r_[mean, np.diag(cov)])
        full.append(np.r_[mean, cov[il,jl]])
        sets.append(encoder(z))
    return {"mean": np.stack(means), "diag": np.stack(diag), "full": np.stack(full), "set": np.stack(sets)}


def fitted_residuals(clouds, masks, rows, groups, x, y, keys, train, query, arms, df, swaps=None):
    train_pids = {row[k] for i,row in enumerate(rows) if train[i] for k in ("source_id","target_id")}
    embedded, _ = probe.fit_projection(clouds, masks, train_pids, 16, None)
    feature = feature_sets(embedded, [r["source_id"] for r in rows])
    phases = {key: train & np.array([item == key for item in keys]) for key in set(keys)}
    supported = np.array([phases[key].any() for key in keys])
    covered = query & supported
    delta = y - x
    common = np.zeros_like(delta)
    for key, select in phases.items():
        if select.any():
            common[np.array([item == key for item in keys])] = average(delta[select], groups[select])
    output = {}
    for arm in arms:
        raw = feature[arm]
        center = np.zeros_like(raw)
        for key, select in phases.items():
            if select.any():
                center[np.array([item == key for item in keys])] = average(raw[select], groups[select])
        fit = weighted_ridge((raw-center)[train], (delta-common)[train], probe.weights(groups[train]), df)
        if fit is None:
            continue
        coef, alpha, rank, actual_df = fit
        predicted = (raw-center) @ coef
        output[arm] = dict(correction=predicted, alpha=alpha, rank=rank, df=actual_df)
        if swaps is not None:
            simulated = raw[np.maximum(swaps, 0)] - center
            output[arm]["swapped"] = simulated @ coef
    return output, common, covered


def bootstrap_delta(terms, component, groups, seed=7):
    units = sorted(set(component))
    if len(units) < 2:
        return None
    rng = np.random.default_rng(seed)
    w = probe.weights(groups)
    sums = np.asarray([np.sum(terms[component==g]*w[component==g, None], axis=0) for g in units])
    chosen = rng.integers(len(units), size=(2000, len(units)))
    c,a,b = sums[chosen].sum(1).T
    return np.quantile(np.sqrt(np.maximum(c - 2*a + b,0)/c)-1,[.025,.975]).tolist()


def calibration_and_capacity(clouds, masks, rows, reference, out, wide_training=False):
    lookup = {r["edge_index"]:r for r in rows}
    if wide_training:
        existing = set(reference["ids"])
        extra = [r for r in rows if r["role"] == "fit" and r["edge_index"] not in existing]
        reference = dict(reference)
        reference["ids"] = np.r_[reference["ids"], [r["edge_index"] for r in extra]]
        reference["role"] = np.r_[reference["role"], ["fit"]*len(extra)]
        reference["matched"] = np.r_[reference["matched"], np.zeros(len(extra), bool)]
        reference["swaps"] = np.pad(reference["swaps"], ((0, 0), (0, len(extra))), constant_values=-1)
        for side, key in (("source","source_id"), ("target","target_id")):
            reference[side] = np.vstack((reference[side], [clouds[r[key]].mean(0, dtype=float) for r in extra]))
        reference["mask"] = np.vstack((reference["mask"], [
            masks[r["source_id"]] & masks[r["target_id"]] for r in extra]))
    rows = [lookup[int(i)] for i in reference["ids"]]
    groups = np.array([[r["group_id"],r["trajectory_id"]] for r in rows])
    phase = [probe.time_key(r) for r in rows]
    component = np.array([r["component"] for r in rows])
    study = np.array([r["background_id"] for r in rows])
    roles, matched = reference["role"], reference["matched"]
    x, y, mask = reference["source"].astype(float), reference["target"].astype(float), reference["mask"]
    fit, test = roles == "fit", roles != "fit"
    folds = []
    oof = np.zeros((len(rows),3))
    usable = np.zeros(len(rows),bool)
    for group in sorted(set(component[fit])):
        hold = fit & (component == group)
        outputs, common, covered = fitted_residuals(clouds, masks, rows, groups, x, y, phase, fit & ~hold, hold, ["set"], 6)
        if "set" not in outputs:
            covered[:] = False
        else:
            oof[covered] = residual_terms(y[covered], (x+common)[covered],
                                           (x+common+outputs["set"]["correction"])[covered], mask[covered])
        usable |= covered
        folds.append(dict(component=group, edges=int(hold.sum()), supported=int(covered.sum()),
                          studies=sorted(set(study[hold])), training_edges=int((fit & ~hold).sum())))
    alphas = {}
    for name in ("all","Cuomo","Jerber"):
        valid = usable & ((study == name) if name != "all" else True)
        terms = average(oof[valid], groups[valid]) if valid.any() else None
        alphas[name] = (dict(edges=int(valid.sum()), components=len(set(component[valid])), **describe(terms),
                             alpha_frozen=float(np.clip(terms[1] / terms[2],0,1))) if terms is not None and terms[2] > 0 else
                        dict(edges=int(valid.sum()), components=len(set(component[valid])), alpha_frozen=None))
    output, common_delta, covered = fitted_residuals(clouds,masks,rows,groups,x,y,phase,fit,test,
                                                       ["mean","diag","full","set"],6,reference["swaps"])
    assert (covered[test & matched]).all() and len(output) == 4
    common = x + common_delta
    result, detail = {}, []
    for name, values in output.items():
        prediction = common + values["correction"]
        terms = residual_terms(y,common,prediction,mask)
        scores = breakdown(terms,roles,groups,study,test & matched)
        swap_loss = np.mean([probe.mean_losses(common+s,y,mask) for s in values["swapped"]], axis=0)
        own_loss = probe.mean_losses(prediction,y,mask)
        for role, by_study in scores.items():
            for cohort, score in by_study.items():
                kept = (roles==role) & matched & ((study==cohort) if cohort!="all" else True)
                score["own_minus_swap_mse"] = probe.grouped((swap_loss-own_loss)[kept], groups[kept])
                score["bootstrap_relative_rmse_change_ci95"] = bootstrap_delta(terms[kept],component[kept],groups[kept])
        result[name] = dict(df=values["df"],lambda_ridge=values["alpha"],rank=values["rank"], scores=scores)
    for label, scale in (("global", np.full(len(rows),alphas["all"]["alpha_frozen"],dtype=float)),
                         ("by_study", np.array([alphas[k]["alpha_frozen"] for k in study],dtype=float))):
        supported = np.isfinite(scale)
        if not (supported & test & matched).any():
            continue
        prediction = common + output["set"]["correction"]*np.nan_to_num(scale)[:,None]
        terms = residual_terms(y,common,prediction,mask)
        result[label] = dict(scores=breakdown(terms,roles,groups,study,test & matched & supported))
    kept = test & matched
    for i in np.flatnonzero(kept):
        record = dict(edge=int(reference["ids"][i]),role=roles[i],study=study[i],culture=groups[i,0],
                      trajectory=groups[i,1],component=component[i])
        for arm, values in output.items():
            c,a,b = residual_terms(y[i:i+1],common[i:i+1],(common+values["correction"])[i:i+1],mask[i:i+1])[0]
            detail.append(dict(record,arm=arm,common_mse=float(c),alignment=float(a),correction_mse=float(b)))
    filename = "wide_training_components.csv" if wide_training else "matched_components.csv"
    with (out/filename).open("w",newline="") as f:
        writer=csv.DictWriter(f,list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    return dict(folds=folds, alpha_train_oof=alphas, fits=result, label_edges=int(fit.sum()),
                evaluated_edges={r:int((kept & (roles==r)).sum()) for r in set(roles[kept])})


def sample_noise(clouds, masks, rows, reference):
    by_role = {int(i):bool(m) for i,m in zip(reference["ids"],reference["matched"])}
    report = {}
    for role in ("development","historical_dev"):
        report[role] = {}
        for name in ("Cuomo","Jerber"):
            report[role][name] = {}
            for n in (16,32):
                eligible = [r for r in rows if r["role"]==role and r["background_id"]==name and by_role.get(r["edge_index"],False)
                            and min(len(clouds[r[k]]) for k in ("source_id","target_id"))>=2*n]
                phase = defaultdict(list)
                for r in eligible:
                    phase[probe.time_key(r)].append(r)
                items = [r for v in phase.values() if len({r["group_id"] for r in v}) >= 2 for r in v]
                if not items:
                    continue
                groups = np.array([[r["group_id"],r["trajectory_id"]] for r in items])
                pids={r[k] for r in items for k in ("source_id","target_id")}
                draws = []
                for a in range(20):
                    means={}
                    for pid in sorted(pids):
                        z=clouds[pid]
                        order=np.random.default_rng(probe.keyed_seed(7,pid,n,a)).permutation(len(z))[:2*n]
                        means[pid]=z[order].reshape(2,n,-1).mean(axis=1,dtype=float)
                    vals = np.stack([means[r["target_id"]]-means[r["source_id"]] for r in items])
                    for key in set(probe.time_key(r) for r in items):
                        same=np.array([probe.time_key(r)==key for r in items])
                        vals[same] -= average(vals[same],groups[same])
                    measured = np.stack([masks[r["source_id"]] & masks[r["target_id"]] for r in items])
                    z1,z2=np.where(measured[:,None,:],vals,0).transpose(1,0,2)
                    size = measured.sum(1)
                    # Half measurements overlap only through the fixed original cell bag.
                    noise = ((z1-z2)**2).sum(1)/size/2
                    signal = (z1*z2).sum(1)/size
                    draws.append(average(np.c_[signal,noise],groups))
                signal, noise=np.mean(draws,axis=0)
                report[role][name][str(n)]=dict(edges=len(items),cultures=len(set(groups[:,0])),strata=len({probe.time_key(r) for r in items}),
                    replicable_centered_change_mse=float(signal), half_bag_noise_mse=float(noise),
                    ratio_signal_to_noise=float(signal/noise), draws=20)
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.prior/"code"))
    import prepare
    import probe
    args.out.mkdir(parents=True,exist_ok=True)
    frozen,populations,rows,clouds,masks=probe.load(args.prior/"evidence/split_manifest.json",True)
    n1, reference=baseline_replay(args.prior,frozen)
    write(args.out/"n1_risk.json",n1)
    n2n5=calibration_and_capacity(clouds,masks,rows,reference,args.out)
    write(args.out/"n2_n5_calibration_capacity.json",n2n5)
    if sum(fold["supported"] > 0 for fold in n2n5["folds"]) <= 1:
        wide = calibration_and_capacity(clouds, masks, rows, reference, args.out, wide_training=True)
        write(args.out/"n2_wide_training_sensitivity.json", wide)
    write(args.out/"n3_sampling_noise.json",sample_noise(clouds,masks,rows,reference))
