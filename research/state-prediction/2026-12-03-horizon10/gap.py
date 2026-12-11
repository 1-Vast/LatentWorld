"""Diagnose held-out open/direct differences using the saved fold weights."""

import argparse
import json
from pathlib import Path

import numpy as np


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def mse(prediction, truth):
    return np.mean((prediction - truth) ** 2, axis=-1)


def replay(test, base, trained_open, trained_direct, midpoint):
    """Reconstruct the paths and intervene on the otherwise identical middle state."""
    config = json.loads(str(base["config"]))
    basis = base["basis"]
    posterior = test["posterior"]
    actual = test["actual"]
    candidate_count = len(base["reference"]) - 2
    if (
        posterior.shape != (len(actual), candidate_count)
        or actual.dtype.kind not in "iu"
        or np.any((actual < 0) | (actual >= candidate_count))
    ):
        raise ValueError("Invalid origin labels or posterior dimensions")
    origin = test["origin"]
    middle = test["middle"]
    centered = (origin[:, None] - base["clock_reference"][:candidate_count]) / base["clock_scale"]
    distance = np.einsum("nsg,gh,nsh->ns", centered, base["clock_metric"], centered)
    logits = -distance / (2 * origin.shape[1] * base["temperature"])
    probability = np.exp(logits - logits.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(probability, posterior, rtol=1e-7, atol=1e-9)

    def encode(rna, stage):
        residual = rna - base["reference"][stage]
        if config["phase"]:
            tangent = base["tangent"][stage]
            phase = 12 * np.tanh((residual @ tangent) / (12 * max(1e-12, tangent @ tangent)))
            residual = residual - phase[:, None] * tangent
        head = residual @ basis
        side = residual - head @ basis.T
        if config["phase"]:
            head = np.column_stack((head, phase * base["phase_unit"]))
        return head, side

    def advance(state, stage, hours, weights):
        head, side = state
        updated = head @ weights[f"map{hours}"][stage]
        if weights is not base:
            scale = weights["scale"]
            updated += (scale * np.tanh(head / scale) - head) * weights[f"bend{hours}"][stage]
        return updated, side * config["tail"] ** hours

    def decode(state, stage):
        head, side = state
        core = head[:, :config["rank"]]
        rna = base["reference"][stage] + core @ basis.T + side
        if config["decode_gain"]:
            rna += config["decode_gain"] * (core @ base["decoder"][stage])
        if config["phase"]:
            rna += (head[:, -1:] / base["phase_unit"]) * base["tangent"][stage]
        radius = config["radius"]
        norm = (rna - rna.mean(axis=1, keepdims=True)) / np.maximum(
            rna.std(axis=1, keepdims=True), 1e-8
        )
        return (1 - radius) * rna + radius * norm

    paths = {key: [] for key in (
        "midpoint", "open", "restart", "reencoded", "same_direct", "direct", "root_open", "root_direct"
    )}
    for stage in range(candidate_count):
        start = encode(origin, stage)
        first = advance(start, stage, 1, trained_open)
        predicted_middle = decode(first, stage + 1)
        measured = encode(middle, stage + 1)
        reencoded = encode(predicted_middle, stage + 1)
        root_first = advance(start, stage, 1, base)
        paths["midpoint"].append(predicted_middle)
        for key, state in (("open", first), ("restart", measured), ("reencoded", reencoded)):
            paths[key].append(decode(advance(state, stage + 1, 1, trained_open), stage + 2))
        for key, weights in (("same_direct", trained_open), ("direct", trained_direct), ("root_direct", base)):
            paths[key].append(decode(advance(start, stage, 2, weights), stage + 2))
        paths["root_open"].append(decode(advance(root_first, stage + 1, 1, base), stage + 2))

    mixture = {}
    known = {}
    for key, values in paths.items():
        candidates = np.stack(values, axis=1)
        mixture[key] = np.einsum("ns,nsg->ng", posterior, candidates)
        known[key] = candidates[np.arange(len(actual)), actual]
    expected = {key: test[key] for key in paths if key not in {"midpoint", "reencoded"}}
    expected["midpoint"] = midpoint
    replay_errors = {}
    for key, expected_value in expected.items():
        np.testing.assert_allclose(mixture[key], expected_value, rtol=1e-7, atol=1e-9, err_msg=key)
        replay_errors[key] = float(np.max(np.abs(mixture[key] - expected_value)))
    np.testing.assert_allclose(known["open"], test["oracle"], rtol=1e-7, atol=1e-9, err_msg="oracle")
    replay_errors["oracle"] = float(np.max(np.abs(known["open"] - test["oracle"])))
    return mixture, known, replay_errors


def query_metrics(test, mixture, known):
    truth = test["truth"]
    middle = test["middle"]
    results = {}
    endpoint = {name: mse(test[name], truth) for name in ("open", "same_direct", "direct", "root_open", "root_direct")}
    results.update({f"endpoint_mse/{name}": value for name, value in endpoint.items()})
    error = test["open"] - truth
    difference = test["same_direct"] - test["open"]
    size = np.mean(difference ** 2, axis=1)
    cross = 2 * np.mean(difference * error, axis=1)
    gap = endpoint["same_direct"] - endpoint["open"]
    np.testing.assert_allclose(size + cross, gap, rtol=1e-9, atol=1e-12)
    results.update({"gap/direct_minus_open": gap, "gap/squared_disagreement": size,
                    "gap/cross_term": cross, "gap/reconstruction_error": size + cross - gap})

    for clock, forecasts in (("posterior", mixture), ("actual", known)):
        prefix = f"middle/{clock}"
        predicted = mse(forecasts["open"], truth)
        reencoded = mse(forecasts["reencoded"], truth)
        restarted = mse(forecasts["restart"], truth)
        results.update({
            f"{prefix}/midpoint_mse": mse(forecasts["midpoint"], middle),
            f"{prefix}/predicted_middle_endpoint_mse": predicted,
            f"{prefix}/reencoded_predicted_middle_endpoint_mse": reencoded,
            f"{prefix}/measured_middle_endpoint_mse": restarted,
            f"{prefix}/measured_minus_propagated": restarted - predicted,
            f"{prefix}/measured_minus_reencoded": restarted - reencoded,
            f"{prefix}/reencoded_minus_propagated": reencoded - predicted,
        })
    actual, posterior = test["actual"], test["posterior"]
    results.update({
        "clock/true_stage_mass": posterior[np.arange(len(actual)), actual],
        "clock/argmax_correct": (posterior.argmax(axis=1) == actual).astype(float),
        "clock/oracle_minus_posterior_open": mse(known["open"], truth) - endpoint["open"],
        "clock/oracle_minus_posterior_restart": mse(known["restart"], truth) - mse(mixture["restart"], truth),
    })

    root_gap = mse(test["root_open"], test["root_direct"])
    results["disagreement/root_mse"] = root_gap
    for name, direct in (("same_fit", "same_direct"), ("separately_tuned", "direct")):
        prefix = f"disagreement/{name}"
        disagreement = mse(test["open"], test[direct])
        open_delta = endpoint["open"] - endpoint["root_open"]
        direct_delta = endpoint[direct] - endpoint["root_direct"]
        results.update({
            f"{prefix}/mse": disagreement,
            f"{prefix}/change": disagreement - root_gap,
            f"{prefix}/open_endpoint_change": open_delta,
            f"{prefix}/direct_endpoint_change": direct_delta,
            f"{prefix}/mean_endpoint_change": (open_delta + direct_delta) / 2,
        })

    tags = ("neither", "future", "agreement", "both")
    for route in ("open", "direct", "disagreement"):
        scores = {tag: mse(test[f"{tag}_{route}"], truth) if route != "disagreement"
                  else mse(test[f"{tag}_open"], test[f"{tag}_direct"]) for tag in tags}
        neither, future, agreement, both = (scores[tag] for tag in tags)
        prefix = f"factorial/{route}"
        results.update({f"{prefix}/{tag}_mse": scores[tag] for tag in tags})
        results.update({
            f"{prefix}/future_only_minus_neither": future - neither,
            f"{prefix}/agreement_only_minus_neither": agreement - neither,
            f"{prefix}/both_minus_neither": both - neither,
            f"{prefix}/add_future_given_agreement": both - agreement,
            f"{prefix}/add_agreement_given_future": both - future,
            f"{prefix}/interaction": both - future - agreement + neither,
        })
    return results


def endpoint_tradeoff(scores):
    flags = {}
    for condition in ("same_fit", "separately_tuned"):
        prefix = f"disagreement/{condition}"
        narrower = scores[f"{prefix}/change"] < -1e-12
        flags[condition] = {
            f"reduced_disagreement_and_higher_{name}_endpoint_error":
                narrower and scores[f"{prefix}/{name}_endpoint_change"] > 1e-12
            for name in ("open", "direct", "mean")
        }
    return flags


def summarize(by_group):
    macro = {key: float(np.mean([metrics[key] for metrics in by_group.values()]))
             for key in next(iter(by_group.values()))}
    return {"macro": macro, "by_group": by_group, "tradeoff_macro": endpoint_tradeoff(macro),
            "tradeoff_by_group": {group: endpoint_tradeoff(row) for group, row in by_group.items()}}


def analyze_fold(fold):
    test = read_npz(fold / "test.npz")
    groups = test["groups"].astype(str)
    mixture, known, replay_errors = replay(
        test, read_npz(fold / "base.npz"), read_npz(fold / "open.npz"),
        read_npz(fold / "direct.npz"), read_npz(fold / "midpoint.npz")["predicted"],
    )
    rows = query_metrics(test, mixture, known)
    by_group = {}
    for group in np.unique(groups):
        mask = groups == group
        by_group[group] = {name: float(values[mask].mean()) for name, values in rows.items()}
    return {
        **summarize(by_group),
        "query_count": len(groups),
        "queries_by_group": {group: int(np.count_nonzero(groups == group)) for group in by_group},
        "replay_max_abs_errors": replay_errors,
        "max_abs_query_gap_reconstruction_error": float(np.max(np.abs(rows["gap/reconstruction_error"]))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    studies = {}
    incomplete = {}
    expected = ("test.npz", "midpoint.npz", "base.npz", "open.npz", "direct.npz")
    for fold in sorted(args.runs.glob("*/*/fold*")):
        if not fold.is_dir():
            continue
        study, feature, name = fold.relative_to(args.runs).parts
        missing = [file for file in expected if not (fold / file).is_file()]
        if missing:
            incomplete[f"{study}/{feature}/{name}"] = missing
            continue
        entry = studies.setdefault(study, {}).setdefault(feature, {"folds": {}})
        entry["folds"][name] = analyze_fold(fold)
    if not studies:
        raise SystemExit(f"No complete study/feature/fold export under {args.runs}")
    for features in studies.values():
        for entry in features.values():
            pooled = {}
            for fold in entry["folds"].values():
                if set(pooled) & set(fold["by_group"]):
                    raise ValueError("An independent test group appears in more than one outer fold")
                pooled.update(fold["by_group"])
            entry["overall"] = summarize(pooled)
            entry["out_of_fold_group_count"] = len(pooled)

    result = {
        "metric": "Mean squared difference over RNA features per query, mean of queries within each biological group, and equal weight per group.",
        "gap_sign": "MSE(same_direct) - MSE(open). d = same_direct - open, e = open - truth.",
        "effect_sign": "Outcome under intervention minus outcome under control. Negative MSE difference is improvement.",
        "incomplete_fold_exports": incomplete,
        "studies": studies,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.out} ({sum(len(v) for v in studies.values())} study/feature sets, {len(incomplete)} incomplete fold exports)")


if __name__ == "__main__":
    main()
