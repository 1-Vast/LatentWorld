"""N6. Reconcile the saved H1 and rollout comparisons on identical observations."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_file(path, evidence_root, manifest, digest):
    key = path.relative_to(evidence_root.parent).as_posix()
    value = digest(path)
    if value != manifest[key]["sha256"]:
        raise ValueError(f"Hash mismatch for {key}")
    return value


def strict_rows(development, historical):
    """Verify the frozen seed-7 intersection across the two saved runs."""
    dev_id, hist_id = development["edge"], historical["edge"]
    take = historical["role"] != "historical_dev"
    np.testing.assert_array_equal(dev_id, hist_id[take])
    for field in ("matched", "mask", "role", "culture", "trajectory", "source", "target"):
        np.testing.assert_array_equal(development[field], historical[field][take])
    masks = []
    for name in ("current_swap", "history_swap"):
        first, second = development[name], historical[name][:, take]
        np.testing.assert_array_equal(np.where(first >= 0, dev_id[first], -1),
                                      np.where(second >= 0, hist_id[second], -1))
        masks.append(historical[name][0] >= 0)
    np.testing.assert_array_equal(historical["matched"], masks[0] & masks[1])
    return np.flatnonzero(historical["matched"])


def scores(frame, observed, response, predictions, indices, weight_fn, swapped=None):
    """Measure endpoint RNA error and improvement over the common response."""
    if not len(indices):
        return None, []
    directions = observed[indices]
    groups = [(frame[i]["group_id"], frame[i]["trajectory_id"]) for i in indices]
    weight = weight_fn(groups)
    difference = {name: guess[indices] - response[indices] for name, guess in predictions.items()}
    mse = {name: np.sum(np.where(directions, error**2, 0), axis=1) / directions.sum(1)
           for name, error in difference.items()}
    base = mse["train_common"]
    result = {
        "rows": len(indices),
        "cultures": len({group for group, _ in groups}),
        "identity_components": len({frame[i]["component"] for i in indices}),
        "metrics": {},
    }
    detail = []
    for name, values in mse.items():
        aggregate = float(np.average(values, weights=weight))
        base_mean = float(np.average(base, weights=weight))
        metric = {
            "delta_rmse": aggregate**0.5,
            "specific_r2": 1 - aggregate / base_mean if base_mean > 1e-12 else None,
        }
        if swapped and name in swapped:
            alternatives = swapped[name][:, indices]
            error = (alternatives - response[None, indices])**2
            swap_mse = (np.sum(np.where(directions[None], error, 0), axis=2) / directions.sum(1)).mean(0)
            metric["swap_minus_own_mse"] = float(np.average(swap_mse - values, weights=weight))
            metric["swap_rmse"] = float(np.average(swap_mse, weights=weight))**0.5
        else:
            swap_mse = [None] * len(indices)
        result["metrics"][name] = metric
        for i, own, swap in zip(indices, values, swap_mse):
            row = frame[i]
            detail.append({
                "role": row["role"],
                "study": row["background_id"],
                "culture": row["group_id"],
                "trajectory": row["trajectory_id"],
                "component": row["component"],
                "edge": row["edge_index"],
                "first_edge": row.get("first_edge", row["edge_index"]),
                "arm": name,
                "mse": float(own),
                "swap_mse": float(swap) if swap is not None else None,
                "genes": int(observed[i].sum()),
            })
    return result, detail


def context(rows, keys, schedule_key):
    return np.asarray([[schedule_key(row) == key for key in keys] for row in rows], dtype=float)


def common_by_context(schedule, fit, delta, groups, weight_fn):
    common = []
    for current in schedule:
        ix = np.flatnonzero(fit & np.all(schedule == current, axis=1))
        if not len(ix):
            raise ValueError("Evaluation row has no shared training schedule support")
        common.append(np.average(delta[ix], axis=0, weights=weight_fn(groups[ix])))
    return np.stack(common)


def rollout_subset(path, frozen_edge, original_rows, hist, selected):
    records = read(path / "rows.json")
    positions = {row["edge"]: i for i, row in enumerate(records) if row["horizon"] == 1}
    ix = np.array([positions[int(frozen_edge[i])] for i in selected])
    for i, legacy in zip(selected, ix):
        row = records[legacy]
        assert row["start"] == original_rows[i]["source_id"] and row["end"] == original_rows[i]["target_id"]
        assert row["role"] == original_rows[i]["role"]
    with np.load(path / "predictions.npz", allow_pickle=False) as saved:
        assert saved["support"][ix].all()
        for field in ("source", "target", "mask"):
            np.testing.assert_array_equal(saved[field][ix], hist[field][selected])
        return {f"original_rollout_{name}": saved[name][ix].astype(float) for name in ("T1", "T2", "TD")}


def row_groups(rows):
    return np.asarray([[r["group_id"], r["trajectory_id"]] for r in rows])


def endpoint_comparison(hist, strict, frozen_rows, clouds, prior, previous, alpha):
    rows = [frozen_rows[i] for i in strict]
    fit = np.asarray([r["role"] == "fit" for r in rows])
    groups = row_groups(rows)
    keys = sorted({previous.time_key(row) for row, train in zip(rows, fit) if train})
    schedule = context(rows, keys, previous.time_key)
    origin, target = (hist[name][strict].astype(float) for name in ("source", "target"))
    observed = hist["mask"][strict]
    common = common_by_context(schedule, fit, target - origin, groups, previous.weights)
    baseline = origin + common
    delta = target - baseline
    set_encoder = previous.fit_set_features(clouds, 7)
    # The first 16 columns of the original map match the mean-state width.
    pids = [r["source_id"] for r in rows]
    signals = {
        "matched_mean_ridge": np.stack([clouds[pid].mean(0) for pid in pids]),
        "matched_set_ridge": np.stack([set_encoder(clouds[pid])[:16] for pid in pids]),
    }
    predictions = {
        "train_common": baseline,
        "original_h1_T1": hist["R1b_T1"][strict].astype(float),
        "original_h1_S4": hist["R1b_S4"][strict].astype(float),
    }
    predictions.update(rollout_subset(prior / "evidence/rollout-historical", hist["edge"], frozen_rows, hist, strict))
    old_swap = hist["current_swap"][:, strict]
    # Frozen legal donors include the full current-state pool, including rows
    # that were omitted from scoring for lacking a separately legal history swap.
    assert np.all(old_swap >= 0)
    donor_pids = sorted({frozen_rows[i]["source_id"] for i in old_swap.ravel()})
    donor_features = {
        "matched_mean_ridge": {pid: clouds[pid].mean(0) for pid in donor_pids},
        "matched_set_ridge": {pid: set_encoder(clouds[pid])[:16] for pid in donor_pids},
    }
    swap = {"original_h1_S4": hist["R1b_S4_swap"][:, strict].astype(float)}
    for name, features in signals.items():
        model = previous.Ridge(np.c_[schedule[fit], features[fit]], delta[fit], groups[fit], alpha, len(keys))
        predictions[name] = baseline + model(np.c_[schedule, features])
        swap[name] = np.stack([
            baseline + model(np.c_[schedule, np.stack([donor_features[name][frozen_rows[i]["source_id"]] for i in trial])])
            for trial in old_swap
        ])
    return rows, observed, target, predictions, swap, int(fit.sum())


def two_step_comparison(manifest, frozen_rows, strict, hist, clouds, masks, means, previous, alpha):
    """Both heads receive the same two step targets and both schedule tokens."""
    preceding = {(row["role"], row["trajectory_id"], row["target_id"]): row for row in manifest["edges"]}
    paths = []
    for position in strict:
        end = frozen_rows[position]
        first = preceding.get((end["role"], end["trajectory_id"], end["source_id"]))
        if first is None:
            continue
        if first["source_time_hours"] + first["elapsed_hours"] != end["source_time_hours"]:
            raise ValueError("Adjacent population clocks disagree")
        paths.append((position, first, end))
    schedule_pairs = {
        (previous.time_key(first), previous.time_key(end)) for _, first, end in paths if end["role"] == "fit"
    }
    admitted = []
    for position, first, end in paths:
        if (previous.time_key(first), previous.time_key(end)) in schedule_pairs:
            admitted.append((position, first, end))
    coverage = Counter(end["role"] for _, _, end in paths)
    if not any(end["role"] == "fit" for _, _, end in admitted):
        return None, coverage
    first_rows = [first for _, first, _ in admitted]
    end_rows = [end for _, _, end in admitted]
    rows = [dict(end, first_edge=first["edge_index"]) for first, end in zip(first_rows, end_rows)]
    groups = row_groups(rows)
    fit = np.asarray([row["role"] == "fit" for row in rows])
    keys = sorted({key for pair in schedule_pairs for key in pair})
    a = context(first_rows, keys, previous.time_key)
    b = context(end_rows, keys, previous.time_key)
    first_schedule = np.c_[a, b, np.zeros(len(rows))]
    second_schedule = np.c_[a, b, np.ones(len(rows))]
    schedule_width = first_schedule.shape[1]
    fit_schedule = np.concatenate([first_schedule[fit], second_schedule[fit]])
    start_ids = [row["source_id"] for row in first_rows]
    middle_ids = [row["source_id"] for row in end_rows]
    end_ids = [row["target_id"] for row in end_rows]
    start_pc = np.stack([clouds[pid].mean(0) for pid in start_ids])
    middle_pc = np.stack([clouds[pid].mean(0) for pid in middle_ids])
    end_pc = np.stack([clouds[pid].mean(0) for pid in end_ids])
    start = np.stack([means[pid] for pid in start_ids])
    middle = np.stack([means[pid] for pid in middle_ids])
    end = np.stack([means[pid] for pid in end_ids])
    observed = np.stack([masks[a] & masks[b] & masks[c] for a,b,c in zip(start_ids, middle_ids, end_ids)])
    ref_rows = np.array([position for position, _, _ in admitted])
    np.testing.assert_array_equal(observed, hist["mask"][ref_rows])
    # Both models see precisely the same labels, including the observed latent
    # midpoint and the RNA change on each leg, in a single pooled Ridge fit.
    target1 = np.c_[middle_pc, middle-start]
    target2 = np.c_[end_pc, end-middle]
    targets = np.concatenate([target1[fit], target2[fit]])
    fit_groups = np.concatenate([groups[fit], groups[fit]])
    common1 = common_by_context(first_schedule, fit, middle-start, groups, previous.weights)
    common2 = common_by_context(second_schedule, fit, end-middle, groups, previous.weights)
    predictions = {"train_common": start + common1 + common2}
    for name, stepwise in (("stepwise_ridge", True), ("direct_ridge", False)):
        second_training = middle_pc if stepwise else start_pc
        features = np.concatenate([start_pc[fit], second_training[fit]])
        model = previous.Ridge(np.c_[fit_schedule, features], targets, fit_groups, alpha, schedule_width)
        first = model(np.c_[first_schedule, start_pc])
        second_state = first[:, :start_pc.shape[1]] if stepwise else start_pc
        second = model(np.c_[second_schedule, second_state])
        predictions[name] = start + first[:, start_pc.shape[1]:] + second[:, start_pc.shape[1]:]
    train_edges = {r["edge_index"] for i in np.flatnonzero(fit) for r in (first_rows[i], end_rows[i])}
    return (rows, observed, end, predictions, 2*int(fit.sum()), len(train_edges)), coverage


def evaluate(rows, mask, target, pred, previous, swapped=None):
    result, details = {}, []
    for role in ("development", "historical_dev"):
        result[role] = {}
        for study in ("all", "Cuomo", "Jerber"):
            indices = np.array([i for i, r in enumerate(rows)
                                if r["role"] == role and study in ("all", r["background_id"])], dtype=int)
            summary, detail = scores(rows, mask, target, pred, indices, previous.weights, swapped)
            result[role][study] = summary
            if study == "all":
                details.extend(detail)
    return result, details


def run(prior, out):
    sys.path.insert(0, str(prior / "code"))
    import probe as previous
    from prepare import digest, save

    evidence = prior / "evidence"
    archive = read(evidence / "artifacts.json")["files"]
    manifest_file = evidence / "split_manifest.json"
    frozen = read(evidence / "frozen_config.json")
    assert digest(manifest_file) == frozen["split_sha256"]
    original_rollout = evidence / "rollout-historical"
    paths = [evidence / role / "predictions.npz" for role in ("development-final", "historical-7")]
    checked = {
        path.relative_to(prior).as_posix(): verify_file(path, evidence, archive, digest)
        for path in (*paths, original_rollout/"rows.json", original_rollout/"predictions.npz")
    }
    alpha = 100
    configs = read(evidence / "rollout-development/configs.json")
    assert digest(evidence/"rollout-development/configs.json") == frozen["rollout_config_sha256"]
    assert configs["T2"]["alpha"] == configs["TD"]["alpha"] == alpha
    out.mkdir(exist_ok=True, parents=True)
    manifest, pop, _, raw, masks = previous.load(manifest_file, True)
    by_edge = {r["edge_index"]: r for r in manifest["edges"]}
    means = {pid: matrix.mean(axis=0, dtype="f8") for pid, matrix in raw.items()}
    with np.load(paths[0], allow_pickle=False) as dev, np.load(paths[1], allow_pickle=False) as hist:
        strict = strict_rows(dev, hist)
        frozen_rows = [by_edge[int(edge)] for edge in hist["edge"]]
        np.testing.assert_array_equal(hist["role"], [row["role"] for row in frozen_rows])
        np.testing.assert_array_equal(hist["culture"], [row["group_id"] for row in frozen_rows])
        np.testing.assert_array_equal(hist["trajectory"], [row["trajectory_id"] for row in frozen_rows])
        np.testing.assert_array_equal(hist["mask"], [masks[row["source_id"]] & masks[row["target_id"]] for row in frozen_rows])
        for stored, key in (("source", "source_id"), ("target", "target_id")):
            np.testing.assert_array_equal(hist[stored], np.stack([means[row[key]] for row in frozen_rows]).astype("f4"))
        pids = hist["R1b_population_ids"]
        clouds = {str(pid): value[:pop[pid]["cells"]].astype(float)
                  for pid, value in zip(pids, hist["R1b_embeddings"])}
        if set(clouds) != set(raw):
            raise ValueError("Frozen PCA cache does not cover the original population census")
        h1, mask, truth, pred, swap, labels = endpoint_comparison(hist, strict, frozen_rows, clouds, prior, previous, alpha)
        result1, detail1 = evaluate(h1, mask, truth, pred, previous, swap)
        result2, coverage2 = two_step_comparison(manifest, frozen_rows, strict, hist, clouds, masks, means, previous, alpha)
    scores2, detail2 = None, []
    labels2, unique2 = 0, 0
    if result2 is not None:
        rows, mask, truth, pred, labels2, unique2 = result2
        scores2, detail2 = evaluate(rows, mask, truth, pred, previous)
    with (out / "per_edge.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, ["horizon", *detail1[0]])
        writer.writeheader()
        writer.writerows(dict(horizon=1, **row) for row in detail1)
        writer.writerows(dict(horizon=2, **row) for row in detail2)
    status = {
        "prior_sha256": checked,
        "split_sha256": frozen["split_sha256"],
        "fixed_ridge_alpha": alpha,
        "evaluation": "Seed 7 historical development replay on the frozen H1 legal-swap row set",
        "h1": {
            "common_response": "Culture and trajectory weighted fit-only displacement within original H1 timing keys",
            "matched_train_labels_each": labels,
            "matched_train_input_dimensions_each": 16,
            "condition_exposure": "Full measured current population, known schedule and shared observed genes",
            "original_arms": "Saved comparisons scored on these same rows. Their original training label counts differ.",
            "results": result1,
        },
        "h2": {
            "support": "Exactly adjacent windows terminating in a strict H1 edge and supported by fit schedule pair",
            "candidate_windows_by_role": coverage2,
            "matched_train_labels_each": labels2,
            "matched_unique_train_edges_each": unique2,
            "same_schedule_and_output_dimension": True,
            "timing": "Both arms see both known schedule tokens and identical step targets. "
                      "At inference the second step uses a predicted latent state or the initial state, respectively.",
            "swap_scope": "The strict frozen swaps are used for H1. H2 windows inherit receiver eligibility from "
                          "their terminal H1 edge and use an unobserved midpoint in both inference arms.",
            "results": scores2,
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    save(out / "matched_rollout.json", status)
    print(json.dumps({"H1_labels_each": labels, "H2_labels_each": labels2, "H2_windows": coverage2}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.prior.resolve(), args.out)
