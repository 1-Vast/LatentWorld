"""Replay the frozen readout and isolate projection, width and regularization."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def matrices(path, manifest, probe):
    assert probe.digest(path) == read(path.with_name("verify.json"))["npz_sha256"]
    by_edge = {row["edge_index"]: row for row in manifest["edges"]}
    fields = ("source", "target", "mask", "role", "matched", "edge", "current_swap",
              "R1b_population_ids", "R1b_embeddings", "R1b_S0", "R1b_T1", "R1b_S4", "R1b_S4_swap")
    with np.load(path, allow_pickle=False) as saved:
        data = {name: saved[name] for name in fields}
    rows = [by_edge[int(edge)] for edge in data["edge"]]
    np.testing.assert_array_equal(data["role"], [row["role"] for row in rows])
    groups = np.array([[row["group_id"], row["trajectory_id"]] for row in rows])
    phase = [probe.time_key(row) for row in rows]
    keys = sorted({key for row, key in zip(rows, phase) if row["role"] == "fit"})
    schedule = np.array([[key == known for known in keys] for key in phase], dtype=float)
    assert np.all(schedule.sum(1) == 1)
    n_cells = {row["population"]: row["cells"] for row in manifest["populations"]}
    embeddings = {str(pid): vectors[:n_cells[pid]].astype(float)
                  for pid, vectors in zip(data["R1b_population_ids"], data["R1b_embeddings"])}
    origin, target = data["source"].astype(float), data["target"].astype(float)
    assert data["mask"].any(1).all()
    return data, rows, groups, phase, schedule, embeddings, origin, target


def phase_mean(values, schedule, fit, groups, probe):
    means = []
    for column in schedule.T:
        use = fit & column.astype(bool)
        assert use.any()
        means.append(np.average(values[use], axis=0, weights=probe.weights(groups[use])))
    return schedule @ np.stack(means)


def metadata(row):
    return dict(edge=row["edge_index"], role=row["role"], study=row["background_id"],
                culture=row["group_id"], trajectory=row["trajectory_id"], component=row["component"],
                source_hours=row["source_time_hours"], interval_hours=row["elapsed_hours"])


def moments_product(a, b, mask):
    return np.sum(np.where(mask, a*b, 0), axis=1) / mask.sum(1)


def r1(data, rows, groups, schedule, embeddings, origin, target, seed, alpha, probe):
    fit = data["role"] == "fit"
    scored = np.flatnonzero(~fit & data["matched"])
    swap = data["current_swap"][:, scored]
    assert np.all(swap >= 0)
    feature_map = probe.fit_set_features(embeddings, seed)
    signal = np.stack([feature_map(embeddings[row["source_id"]]) for row in rows])
    features = np.c_[schedule, signal]
    # The same linear smoother is applied jointly to the two target blocks.
    target_blocks = np.c_[origin, target-origin]
    model = probe.Ridge(features[fit], target_blocks[fit], groups[fit], alpha, schedule.shape[1])
    estimate_x, estimate_delta = np.split(model(features), 2, axis=1)
    s4 = estimate_x + estimate_delta
    replay_error = float(np.max(np.abs(s4 - data["R1b_S4"])))
    assert replay_error < 2e-6, replay_error
    common = phase_mean(target-origin, schedule, fit, groups, probe)
    np.testing.assert_allclose(origin+common, data["R1b_T1"], atol=2e-6, rtol=0)
    phase_bias = phase_mean(estimate_delta-common, schedule, fit, groups, probe)[scored]

    truth, observed = target[scored], data["mask"][scored]
    origin = origin[scored]
    common = common[scored]
    s4 = s4[scored]
    q = estimate_x[scored] - origin
    d = estimate_delta[scored] - common
    r = truth - origin - common
    dot = lambda a, b: moments_product(a, b, observed)
    preds = {
        "common": origin + common,
        "original_schedule": data["R1b_S0"][scored],
        "original_S4": s4,
        "half_original_correction": origin + common + 0.5*(q+d),
        "observed_origin": origin + estimate_delta[scored],
        "observed_origin_phase_centered": origin + common + d - phase_bias,
        "origin_reconstruction_only": estimate_x[scored] + common,
    }
    scores = {key: probe.mean_losses(pred, truth, observed) for key, pred in preds.items()}
    scores.update({"origin_error_energy": dot(q,q), "response_correction_energy": dot(d,d),
                   "origin_alignment": dot(r,q), "response_alignment": dot(r,d),
                   "origin_response_cross": 2*dot(q,d)})
    excess = (scores["origin_error_energy"] + scores["response_correction_energy"]
              - 2*scores["origin_alignment"] - 2*scores["response_alignment"] + scores["origin_response_cross"])
    np.testing.assert_allclose(excess, scores["original_S4"]-scores["common"], rtol=0, atol=1e-12)
    swapped = {key: np.zeros(len(scored)) for key in
               ("original_S4", "observed_origin", "origin_reconstruction_only", "response_only_swapped",
                "half_original_correction")}
    swap_error = 0.
    for i, index in enumerate(swap):
        bx, bd = np.split(model(np.c_[schedule[scored], signal[index]]), 2, axis=1)
        original_swap = bx + bd
        swap_error = max(swap_error, float(np.max(np.abs(original_swap - data["R1b_S4_swap"][i, scored]))))
        for key, prediction in zip(swapped, (original_swap, origin+bd, bx+common, estimate_x[scored]+bd,
                                             0.5*(origin+common+original_swap))):
            swapped[key] += probe.mean_losses(prediction, truth, observed) / len(swap)
    assert swap_error < 2e-6, swap_error
    scores.update({f"swap_{key}": value for key, value in swapped.items()})
    return [dict(metadata(rows[i]), seed=seed, **{key: float(val[j]) for key, val in scores.items()})
            for j,i in enumerate(scored)], {"own": replay_error, "swap": swap_error}


def fixed_centered_ridge(x, residual, fit, groups, scale, probe, alpha):
    z = x / scale
    weights = probe.weights(groups[fit])
    weights *= len(weights) / weights.sum()
    train = z[fit]
    gram = train.T @ (train * weights[:, None])
    regularized = gram + alpha*np.eye(z.shape[1])
    coef = np.linalg.solve(regularized, (train*weights[:, None]).T @ residual[fit])
    return z @ coef, float(np.trace(np.linalg.solve(regularized, gram)))


def r2(matrices_entry, state, masks, raw, probe, audit):
    data, rows, groups, phase, schedule, old_embedding, origin, target = matrices_entry
    fit = (data["role"] == "fit") & data["matched"]
    test = (data["role"] != "fit") & data["matched"]
    delta = target-origin
    common = phase_mean(delta, schedule, fit, groups, probe)
    residual = delta-common
    score_idx = np.flatnonzero(test)
    candidates, dfs = {}, {}
    train_pids = {row[name] for i,row in enumerate(rows) if fit[i] for name in ("source_id", "target_id")}
    new_embedding, _ = probe.fit_projection(raw, masks, train_pids, 16, None)
    for basis, embeddings in (("full_train_pca", old_embedding), ("strict_train_pca", new_embedding)):
        encoder = probe.fit_set_features(embeddings, 7)
        means = np.stack([embeddings[row["source_id"]].mean(0) for row in rows])
        set64 = np.stack([encoder(embeddings[row["source_id"]]) for row in rows])
        for name, features in (("mean16", means), ("set16", set64[:, :16]), ("set64", set64)):
            centered = features - phase_mean(features, schedule, fit, groups, probe)
            old_scale = features[fit].std(0)
            old_scale[old_scale < 1e-7] = 1
            weights = probe.weights(groups[fit])
            new_scale = np.sqrt(np.average(centered[fit]**2, axis=0, weights=weights))
            new_scale[new_scale < 1e-8] = 1
            old_model = probe.Ridge(np.c_[schedule, features][fit], residual[fit], groups[fit], 100, schedule.shape[1])
            coeff, _, _, df = audit.weighted_ridge(centered[fit], residual[fit], weights, 6)
            shift_only, df_shift = fixed_centered_ridge(centered,residual,fit,groups,old_scale,probe,100)
            fixed, df_fixed = fixed_centered_ridge(centered,residual,fit,groups,new_scale,probe,100)
            for mode, correction, dof in (
                ("original_alpha100", old_model(np.c_[schedule,features]), None),
                ("phase_center_original_scale_alpha100", shift_only, df_shift),
                ("phase_center_within_scale_alpha100", fixed, df_fixed),
                ("phase_center_within_scale_df6", centered @ coeff, df),
            ):
                key = f"{basis}/{name}/{mode}"
                candidates[key] = correction
                dfs[key] = dof
    observed = data["mask"][test]
    rows_out = []
    common_mse = probe.mean_losses((origin+common)[test], target[test], observed)
    state_values = {"n5":read(state/"evidence/n2_n5_calibration_capacity.json"),
                    "n6":read(state/"evidence/n6/matched_rollout.json")}
    comparisons = {}
    for key, c in candidates.items():
        mse = probe.mean_losses((origin+common+c)[test], target[test], observed)
        vals = np.asarray([[common_mse[j], mse[j]] for j in range(len(mse))])
        for role in ("development", "historical_dev"):
            use = data["role"][test] == role
            rmse = probe.grouped(mse[use], groups[test][use])**.5
            if key.endswith("phase_center_within_scale_df6") and key.startswith("strict_train_pca"):
                if "/mean16/" in key or "/set64/" in key:
                    name = "mean" if "/mean16/" in key else "set"
                    comparison = state_values["n5"]["fits"][name]["scores"][role]["all"]["rmse"]
                    assert abs(comparison - rmse) < 2e-7, (role,key,comparison,rmse)
                    comparisons[f"N5/{role}/{name}"] = abs(comparison-rmse)
            if key.startswith("full_train_pca") and key.endswith("original_alpha100"):
                if "/mean16/" in key or "/set16/" in key:
                    name = "mean" if "/mean16/" in key else "set"
                    metrics = state_values["n6"]["h1"]["results"][role]["all"]["metrics"]
                    comparison = metrics[f"matched_{name}_ridge"]["delta_rmse"]
                    assert abs(comparison - rmse) < 2e-7, (role,key,comparison,rmse)
                    comparisons[f"N6/{role}/{name}"] = abs(comparison-rmse)
        rows_out.extend(dict(metadata(rows[i]), arm=key, common_mse=float(v[0]), mse=float(v[1]))
                        for i,v in zip(score_idx, vals))
    return rows_out, {"effective_state_df":dfs,"prior_rmse_replay_errors":comparisons}


def summary(records, metric_names, probe):
    output = {}
    for role in sorted({row["role"] for row in records}):
        use = [row for row in records if row["role"] == role]
        cohorts = sorted({row["study"] for row in use} | {row["culture"] for row in use})
        output[role] = {}
        for cohort in ["all", *cohorts]:
            kept = [row for row in use if cohort in ("all", row["study"], row["culture"])]
            groups = np.array([[row["culture"],row["trajectory"]] for row in kept])
            output[role][cohort] = {
                "edges": len(kept), "culture_count": len(set(groups[:,0])),
                **{key: probe.grouped(np.fromiter((row[key] for row in kept), float),groups)
                   for key in metric_names}}
    return output


def run(args):
    sys.path.insert(0, str(args.prior/"code"))
    sys.path.insert(0, str(args.state/"code"))
    import probe
    import state_audit as audit

    evidence = args.prior/"evidence"
    manifest_path = evidence/"split_manifest.json"
    frozen = read(evidence/"frozen_config.json")
    assert frozen["h1"] == "FAIL"
    assert probe.digest(manifest_path) == frozen["split_sha256"]
    config_path = evidence/"development-final/configs.json"
    assert probe.digest(config_path) == frozen["probe_config_sha256"]
    alpha = read(config_path)["R1b"]["S4"]["alpha"]
    audit.probe = probe
    manifest = read(manifest_path)
    results, r1_rows = {}, []
    args.out.mkdir(exist_ok=False, parents=True)
    for label in ("development-final", "historical-7", "historical-17", "historical-29"):
        path = evidence/label/"predictions.npz"
        seed = read(path.with_name("scores.json"))["seed"]
        entry = matrices(path, manifest, probe)
        data, rows, groups, _, schedule, embeddings, origin, target = entry
        records, errors = r1(data,rows,groups,schedule,embeddings,origin,target,seed,alpha,probe)
        keys = tuple(records[0])[len(metadata(rows[0]))+1:]
        results[label] = {"max_prediction_replay_error":errors, "mse":summary(records, keys, probe)}
        r1_rows.extend(dict(run=label,**row) for row in records)
        if label == "historical-7":
            r2_entry = entry
    write_csv(args.out/"r1_edges.csv",r1_rows)
    results["ridge_alpha"] = alpha
    results["split_sha256"] = frozen["split_sha256"]
    # Historical metrics integrate the loss over the three frozen seeds.
    by_edge = {}
    for row in r1_rows:
        if row["role"] == "historical_dev":
            by_edge.setdefault(row["edge"],[]).append(row)
    assert all(len(repeats)==3 for repeats in by_edge.values())
    merged = [dict(repeats[0],**{key: float(np.mean([row[key] for row in repeats])) for key in keys})
              for repeats in by_edge.values()]
    results["historical_seed_averaged_mse"] = summary(merged,keys,probe)
    audit.write(args.out/"r1.json", results)
    print("R1 complete", flush=True)

    _, _, _, raw, masks = probe.load(manifest_path, True)
    records, info = r2(r2_entry, args.state, masks, raw, probe, audit)
    info["arms"] = {arm:summary([row for row in records if row["arm"] == arm],
                                ("common_mse", "mse"), probe)
                   for arm in sorted({row["arm"] for row in records})}
    data,rows,_,phase,*_ = r2_entry
    support = Counter((row["role"],key, bool(match)) for row,key,match in zip(rows,phase,data["matched"]))
    info["support"] = [dict(role=role,phase=list(key),strict=strict,edges=n)
                       for (role,key,strict),n in sorted(support.items())]
    write_csv(args.out/"r2_edges.csv",records)
    audit.write(args.out/"r2.json",info)
    print("R2 complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
