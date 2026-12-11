"""E01. Compare coupled and independent midpoint readouts at matched cell budgets."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


N = 16
SEEDS = tuple(range(20))
ALPHA = 100
MIN_RMSE_GAIN = 0.03
SPLIT = "334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17"
BASELINES = ("common", "phase_mean_state", "start_frozen_reader", "start_direct", "swapped")
ARMS = (*BASELINES, "observed", "predicted")
TASKS = {
    "N0": "one midpoint bag to the endpoint C minus that same midpoint bag",
    "N1": "one midpoint bag to the endpoint C minus the other midpoint bag",
    "N2": "one midpoint bag to absolute endpoint C",
    "N3": "both midpoint bags to absolute endpoint C",
    "full": "all midpoint cells to full endpoint minus full midpoint, legacy v2 fitting",
}


def audit_cell_order(source, manifest, populations, required, probe):
    path = source / "cell_manifest.tsv.gz"
    assert probe.digest(path) == manifest["checksums"][path.name]
    records = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["population_id"] in required:
                records[row["population_id"]].append((int(row["position"]), row["cell_id"]))
    owner = {}
    for pid in required:
        positions, cells = zip(*sorted(records[pid]))
        assert positions == tuple(range(populations[pid]["cells"]))
        assert hashlib.sha256("\n".join(cells).encode()).hexdigest() == populations[pid]["cell_hash"]
        for cell in cells:
            identity = populations[pid]["study"], cell
            assert identity not in owner, (identity, owner.get(identity), pid)
            owner[identity] = pid
    return len(owner)


def load_design(prior, probe, strict_rows):
    evidence = prior / "evidence"
    manifest_path = evidence / "split_manifest.json"
    frozen = json.loads((evidence / "frozen_config.json").read_text(encoding="utf-8"))
    assert probe.digest(manifest_path) == frozen["split_sha256"] == SPLIT
    manifest, populations, _, clouds, masks = probe.load(manifest_path, True)
    rows = {row["edge_index"]: row for row in manifest["edges"]}
    previous = {(r["role"], r["trajectory_id"], r["target_id"]): r for r in rows.values()}
    paths = [evidence / name / "predictions.npz" for name in ("development-final", "historical-7")]
    for path in paths:
        receipt = json.loads(path.with_name("verify.json").read_text(encoding="utf-8"))
        assert probe.digest(path) == receipt["npz_sha256"]
    with np.load(paths[0], allow_pickle=False) as dev, np.load(paths[1], allow_pickle=False) as hist:
        strict = strict_rows(dev, hist)
        archived = [rows[int(i)] for i in hist["edge"]]
        raw_swaps = hist["current_swap"][:, strict]
        assert raw_swaps.shape == (20, len(strict)) and (raw_swaps >= 0).all()
        pairs = []
        for position in strict:
            last = archived[position]
            first = previous[(last["role"], last["trajectory_id"], last["source_id"])]
            assert first["source_time_hours"] + first["elapsed_hours"] == last["source_time_hours"]
            pairs.append((first["source_id"], last["source_id"], last["target_id"]))
        np.testing.assert_array_equal(
            [masks[a] & masks[b] & masks[c] for a, b, c in pairs], hist["mask"][strict])
        latent = {str(pid): vectors[:len(clouds[str(pid)])]
                  for pid, vectors in zip(hist["R1b_population_ids"], hist["R1b_embeddings"])}

    # A shared population keeps the same bags when it appears on successive paths.
    # Reserve C after A/B when both roles occur anywhere in the fixed intersection.
    inputs = {pid for a, b, _ in pairs for pid in (a, b)}
    endpoints = {c for _, _, c in pairs}
    budgets = {pid: N * (2 * (pid in inputs) + (pid in endpoints)) for pid in inputs | endpoints}
    eligibility = []
    exclusions = []
    for i, (ids, position) in enumerate(zip(pairs, strict)):
        row = archived[position]
        shortage = {pid: [len(clouds[pid]), budgets[pid]] for pid in ids
                    if len(clouds[pid]) < budgets[pid]}
        if shortage:
            exclusions.append(dict(edge=row["edge_index"], role=row["role"], insufficient_cells=shortage))
        else:
            eligibility.append(i)

    donors = []
    retained = []
    audits = []
    for i in eligibility:
        row = archived[strict[i]]
        pid = row["source_id"]
        population = populations[pid]
        same_schedule = [j for j, other in enumerate(archived)
                         if other["role"] == row["role"] and probe.time_key(other) == probe.time_key(row)
                         and other["group_id"] != row["group_id"]]
        legal = []
        excluded_identity = 0
        for j in same_schedule:
            other = archived[j]
            candidate = other["source_id"]
            donor_pop = populations[candidate]
            if (other["source_canonical_donor_id"] == row["source_canonical_donor_id"]
                    or (donor_pop["study"] == population["study"]
                        and set(donor_pop["physical_samples"]) & set(population["physical_samples"]))):
                excluded_identity += 1
                continue
            required = N * (2 + (candidate in endpoints))
            if len(clouds[candidate]) >= required and np.array_equal(masks[pid], masks[candidate]):
                legal.append(j)
        if not legal:
            exclusions.append(dict(edge=row["edge_index"], role=row["role"], reason="no legal swap"))
            continue
        assert set(raw_swaps[:, i]).issubset(legal), row["edge_index"]
        retained.append(i)
        donors.append([archived[j]["source_id"] for j in raw_swaps[:, i]])
        audits.append(dict(swap_candidates=len(legal), swap_identity_exclusions=excluded_identity,
                           swaps_same_component=sum(archived[j]["component"] == row["component"]
                                                    for j in raw_swaps[:, i])))

    receiver = [archived[strict[i]] for i in retained]
    populations_by_path = np.asarray([pairs[i] for i in retained])
    donors = np.asarray(donors).T
    for pid in donors.ravel():
        budgets[pid] = N * (2 + (pid in endpoints))
    required = set(populations_by_path.ravel()) | set(donors.ravel())
    cells = audit_cell_order(Path(manifest["source"]), manifest, populations, required, probe)
    for pid in required:
        assert len(clouds[pid]) == len(latent[pid]) >= budgets[pid]
    return previous, receiver, populations_by_path, donors, budgets, clouds, masks, latent, audits, exclusions, cells


def sample_bags(seed, required, budgets, clouds, latent, keyed_seed):
    state_a, state_b, rna_a, rna_b, rna_c = {}, {}, {}, {}, {}
    for pid in required:
        rng = np.random.default_rng(keyed_seed("E01", seed, pid))
        order = rng.permutation(len(clouds[pid]))[:budgets[pid]]
        if len(order) >= 2 * N:
            a, b = order[:N], order[N:2 * N]
            state_a[pid], state_b[pid] = latent[pid][a].mean(0, dtype=float), latent[pid][b].mean(0, dtype=float)
            rna_a[pid], rna_b[pid] = clouds[pid][a].mean(0, dtype=float), clouds[pid][b].mean(0, dtype=float)
        if len(order) % (2 * N):
            rna_c[pid] = clouds[pid][order[-N:]].mean(0, dtype=float)
    return state_a, state_b, rna_a, rna_b, rna_c


def evaluate(schedule, fit, groups, masks, start, mid, target, swap, predicted,
             probe, common_by_context, legacy=False):
    mean_context = lambda values: common_by_context(schedule, fit, values, groups, probe.weights)
    common = mean_context(target)
    phase = mean_context(mid)
    offset = 0 if legacy else common
    residual = target - offset
    design = np.c_[schedule, mid]
    reader = probe.Ridge(design[fit], residual[fit], groups[fit], ALPHA, schedule.shape[1])
    design_start = np.c_[schedule, start]
    direct = probe.Ridge(design_start[fit], residual[fit], groups[fit], ALPHA, schedule.shape[1])
    predictions = {
        "common": common,
        "phase_mean_state": offset + reader(np.c_[schedule, phase]),
        "observed": offset + reader(design),
        "predicted": offset + reader(np.c_[schedule, predicted]),
        "start_frozen_reader": offset + reader(design_start),
        "start_direct": offset + direct(design_start),
    }
    scores = {name: probe.mean_losses(value, target, masks) for name, value in predictions.items()}
    scores["swapped"] = np.stack([
        probe.mean_losses(offset + reader(np.c_[schedule, draw]), target, masks) for draw in swap
    ]).mean(0)
    for arm in ("observed", "predicted"):
        delta = predictions[arm] - predictions["phase_mean_state"]
        energy = probe.mean_losses(delta, np.zeros_like(delta), masks)
        scores[arm + "_energy"] = energy
        scores[arm + "_alignment"] = (scores["phase_mean_state"] + energy - scores[arm]) / 2
    return scores


def midpoint_prediction(start, mid, schedule, fit, groups, probe):
    design = np.c_[schedule, start]
    return probe.Ridge(design[fit], mid[fit], groups[fit], ALPHA, schedule.shape[1])(design)


def aggregate(vals, groups, probe):
    mse = {name: probe.grouped(vals[name], groups) for name in ARMS}
    rmse = {name: value ** 0.5 for name, value in mse.items()}
    fixed = min(mse["start_frozen_reader"], mse["swapped"])
    gain = {base: mse[base] - mse["observed"] for base in BASELINES}
    relative = {base: 1 - rmse["observed"] / rmse[base] if rmse[base] > 0 else None
                for base in BASELINES}
    alignment = {}
    for arm in ("observed", "predicted"):
        energy = probe.grouped(vals[arm + "_energy"], groups)
        aligned = probe.grouped(vals[arm + "_alignment"], groups)
        denominator = (mse["phase_mean_state"] * energy) ** 0.5
        alignment[arm] = dict(energy=energy, alignment=aligned,
                              normalized_alignment=aligned / denominator if denominator > 0 else None,
                              optimal_scale=aligned / energy if energy > 0 else None)
    return dict(mse=mse, rmse=rmse, observation_gain_mse=gain, observation_gain_relative_rmse=relative,
                original_reference_mse=fixed, observed_gain_mse=fixed - mse["observed"],
                predicted_gain_mse=fixed - mse["predicted"], alignment=alignment)


def synthetic_controls(probe, common_by_context):
    """Train/test simulation of shared sampling error and true future state signal."""
    rng = np.random.default_rng(90301)
    size = 2048
    fit = np.arange(size) < 1024
    groups = np.array([(str(i), str(i)) for i in range(size)])
    design = np.ones((size, 1))
    mask = np.ones((size, 1), dtype=bool)
    state, start = rng.normal(size=(2, size, 1))
    noise = rng.normal(scale=4.0, size=(3, size, N, 1)).mean(2)
    outcomes = {}
    for name, effect in (("shared_noise_only", 0), ("real_midpoint_effect", 3)):
        a, b, c = state * (effect > 0) + noise[0], state * (effect > 0) + noise[1], effect * state + noise[2]
        outcomes[name] = {}
        for task, target in zip(("N0", "N1", "N2"), (c - a, c - b, c)):
            scores = evaluate(design, fit, groups, mask, start, a, target, [np.roll(a, 1, axis=0)],
                              midpoint_prediction(start, a, design, fit, groups, probe), probe, common_by_context)
            outcomes[name][task] = aggregate({k: v[~fit] for k, v in scores.items()}, groups[~fit], probe)
    return outcomes


def summarize(runs, buckets, groups, probe):
    result = {}
    for task, replicates in runs.items():
        result[task] = {}
        for role, selections in buckets.items():
            result[task][role] = {}
            for name, keep in selections.items():
                avg = {k: np.mean([values[k][keep] for _, _, values in replicates], axis=0)
                       for k in replicates[0][2]}
                summary = aggregate(avg, groups[keep], probe)
                individual = [dict(seed=seed, orientation=orientation, **aggregate(
                    {k: v[keep] for k, v in values.items()}, groups[keep], probe))
                              for seed, orientation, values in replicates]
                trial_gain = [record["observed_gain_mse"] for record in individual]
                obs = summary["observed_gain_mse"]
                ref = summary["original_reference_mse"]
                stable = min(trial_gain) > 0 and ref > 0 and 1 - (summary["mse"]["observed"] / ref) ** 0.5 >= MIN_RMSE_GAIN
                summary.update(edges=int(keep.sum()), cultures=len(set(groups[keep, 0])),
                               retention=summary["predicted_gain_mse"] / obs if stable else None,
                               bag_gain_mse_quantiles=np.quantile(trial_gain, [0.05, 0.5, 0.95]).tolist(),
                               bag_trials=individual if name == "all" else None)
                result[task][role][name] = summary
    return result


def run(prior, state, out):
    sys.path.extend([str(prior / "code"), str(state / "code")])
    import probe
    from matched_rollout import common_by_context, context, row_groups, strict_rows

    previous, receivers, path, donors, budgets, clouds, masks, latent, audits, exclusions, cells = (
        load_design(prior, probe, strict_rows))
    role = np.array([r["role"] for r in receivers])
    fit = role == "fit"
    assert fit.any() and (role == "development").any() and (role == "historical_dev").any()
    groups = row_groups(receivers)
    studies = np.array([r["background_id"] for r in receivers])
    schedule_key = lambda r: (probe.time_key(previous[r["role"], r["trajectory_id"], r["source_id"]]),
                              probe.time_key(r))
    keys = sorted({schedule_key(r) for r in receivers if r["role"] == "fit"})
    schedule = context(receivers, keys, schedule_key)
    assert np.all(schedule.sum(1) == 1)
    fixed_mask = np.stack([masks[a] & masks[b] & masks[c] for a, b, c in path])
    assert fixed_mask.any(1).all()
    start_ids, mid_ids, end_ids = path.T
    required = set(path.ravel()) | set(donors.ravel())
    buckets = {}
    for cohort in sorted(set(role)):
        keep = role == cohort
        buckets[cohort] = {"all": keep}
        for label, values in (("study", studies), ("culture", groups[:, 0])):
            buckets[cohort].update({f"{label}/{value}": keep & (values == value) for value in set(values[keep])})

    runs = defaultdict(list)
    out.mkdir(parents=True, exist_ok=True)
    metrics = (*ARMS, "observed_energy", "observed_alignment", "predicted_energy", "predicted_alignment")
    columns = ["task", "seed", "orientation", "role", "study", "culture", "trajectory", "component",
               "edge", "first_edge", "genes", "swap_candidates", "swap_identity_exclusions",
               "swaps_same_component", *metrics]
    with (out / "noise_edges.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()

        def record(task, seed, orientation, start, mid, target, swap, predicted, legacy=False):
            scores = evaluate(schedule, fit, groups, fixed_mask, start, mid, target, swap, predicted,
                              probe, common_by_context, legacy)
            runs[task].append((seed, orientation, scores))
            for i, r in enumerate(receivers):
                first = previous[r["role"], r["trajectory_id"], r["source_id"]]
                writer.writerow(dict(task=task, seed=seed, orientation=orientation, role=r["role"],
                                     study=r["background_id"], culture=r["group_id"], trajectory=r["trajectory_id"],
                                     component=r["component"], edge=r["edge_index"], first_edge=first["edge_index"],
                                     genes=int(fixed_mask[i].sum()), **audits[i],
                                     **{key: scores[key][i] for key in metrics}))

        def gather(mapping, ids):
            return np.stack([mapping[pid] for pid in ids])

        full_state = {pid: latent[pid].mean(0, dtype=float) for pid in required}
        full_start, full_mid = gather(full_state, start_ids), gather(full_state, mid_ids)
        full_rna = {pid: clouds[pid].mean(0, dtype=float) for pid in required}
        record("full", None, "full", full_start, full_mid,
               gather(full_rna, end_ids) - gather(full_rna, mid_ids),
               [gather(full_state, draw) for draw in donors],
               midpoint_prediction(full_start, full_mid, schedule, fit, groups, probe), legacy=True)

        for seed in SEEDS:
            a, b, rna_a, rna_b, rna_c = sample_bags(seed, required, budgets, clouds, latent, probe.keyed_seed)
            endpoint = gather(rna_c, end_ids)
            for orientation, features, own_rna, other_rna in (("A", a, rna_a, rna_b), ("B", b, rna_b, rna_a)):
                start, mid = gather(features, start_ids), gather(features, mid_ids)
                swap = [gather(features, draw) for draw in donors]
                predicted = midpoint_prediction(start, mid, schedule, fit, groups, probe)
                record("N0", seed, orientation, start, mid, endpoint - gather(own_rna, mid_ids), swap, predicted)
                record("N1", seed, orientation, start, mid, endpoint - gather(other_rna, mid_ids), swap, predicted)
                record("N2", seed, orientation, start, mid, endpoint, swap, predicted)
            combined = {pid: (a[pid] + b[pid]) / 2 for pid in a}
            mid = gather(combined, mid_ids)
            # A/B start bags provide separate orientation-matched direct controls for N3.
            for orientation, features in (("A", a), ("B", b)):
                start = gather(features, start_ids)
                predicted = midpoint_prediction(start, mid, schedule, fit, groups, probe)
                record("N3", seed, orientation, start, mid, endpoint,
                       [gather(combined, draw) for draw in donors], predicted)

    result = summarize(runs, buckets, groups, probe)
    paired = {cohort: {
        key: {base: result["N0"][cohort][key]["observation_gain_mse"][base] -
              result["N1"][cohort][key]["observation_gain_mse"][base] for base in BASELINES}
        for key in selections} for cohort, selections in buckets.items()}
    gate = {}
    gate_bases = ("common", "phase_mean_state", "start_direct", "swapped")
    for cohort in ("development", "historical_dev"):
        gate[cohort] = {}
        for task in ("N1", "N2"):
            summary = result[task][cohort]
            cultures = [record for key, record in summary.items() if key.startswith("culture/")]
            gate[cohort][task] = dict(
                aggregate_above_threshold=all(summary["all"]["observation_gain_relative_rmse"][b] is not None
                    and summary["all"]["observation_gain_relative_rmse"][b] >= MIN_RMSE_GAIN for b in gate_bases),
                favorable_cultures=sum(all(r["observation_gain_mse"][base] > 0 for base in gate_bases)
                                       for r in cultures),
                total_cultures=len(cultures))
    receipt = dict(split_sha256=SPLIT, bag_size=N, seeds=SEEDS, ridge_alpha=ALPHA, tasks=TASKS,
                   representation="Frozen R1b PCA of prior fit cells; per-bag means with fixed archived coordinates",
                   fitted_readouts="Fit-only target-specific residual ridge around the fit schedule common, "
                                   "except the v2 full-bag comparator which uses legacy raw target fitting",
                   aggregation="Average repeats within edge, then equal edges within trajectories, "
                               "equal trajectories within cultures, and equal cultures within each cohort",
                   fitting_edges=int(fit.sum()), eligible_edges=dict(Counter(role)), excluded_edges=exclusions,
                   audited_population_cells=cells, swaps_per_edge=int(donors.shape[0]),
                   min_relative_rmse_gain=MIN_RMSE_GAIN, gate_inputs=gate, score=result,
                   same_minus_disjoint_gain_mse=paired, synthetic=synthetic_controls(probe, common_by_context))
    (out / "noise_decoupling.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.prior, args.state, args.out)
