"""Attribute D14–28 within-menu contrast errors of the frozen composition flow."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp


FILES = {
    "functional_snapshot/predictions.npz": "50a9bb0771dfc662cce177a3d7ca9ce5ba68935ea667aa56bc50d162eec1998c",
    "functional_residual/predictions.npz": "b4ae2a8f21578f6ce7288a277101f5fa917cb4ed16abd12979d0660415e66f6e",
    "functional_residual/weights.npz": "6a513846488e6e7e047bef5b5e006455537f162e6fd4339380d5228f9e9aff4f",
    "functional_residual/summary.json": "af17723914753f19ba48486facc50cca54a5310be68d6f734b228c9346ca7860",
}
MENUS = {8: (8, 9, 10), 14: (14, 17), 15: (15, 18), 16: (16, 19)}
SYSTEMS = {"MCF7_DoxoR": (14, 15, 16), "MCF7_PacliR": (8, 14, 15, 16), "T47D_PacliR": (14, 15, 16)}
METHODS = ("feedback", "snapshot", "age", "direct")


def pairs(values):
    left, right = np.triu_indices(len(values), 1)
    return values[left] - values[right]


def log_mix(cut):
    return cut - logsumexp(cut, axis=-1, keepdims=True)


def growth(cut, typed_growth):
    return logsumexp(log_mix(cut) + typed_growth, axis=-1)


def mean_record(rows):
    return {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}


def score(predicted, actual, area):
    chosen = np.isclose(predicted, np.min(predicted), rtol=0, atol=1e-10)
    return {
        "mse": float(np.mean(pairs(predicted - actual) ** 2)),
        "regret_count": float(actual[chosen].mean() - actual.min()),
        "regret_area": float(area[chosen].mean() - area.min()),
    }


def decompose(open_cut, pooled_cut, own_cut, u_open, u_pool, u_own, measured, actual):
    oo, op = growth(open_cut, u_open), growth(open_cut, u_pool)
    po, pp = growth(pooled_cut, u_open), growth(pooled_cut, u_pool)
    own = growth(own_cut, u_own)
    np.testing.assert_allclose(growth(own_cut, measured), actual, rtol=0, atol=1e-12)
    errors = {
        "readout_weight": pairs((oo - po + op - pp) / 2),
        "cut_dependent_rates": pairs((oo - op + po - pp) / 2),
        "sister_cut_difference": pairs(pp - own),
        "conditional_suffix": pairs(own - actual),
    }
    total_error = pairs(oo - actual)
    np.testing.assert_allclose(sum(errors.values()), total_error, rtol=0, atol=1e-12)
    assignment = {k: float(np.mean(v * total_error)) for k, v in errors.items()}
    return assignment, float(np.mean((pairs(own - actual)) ** 2))


def typed_direction(u_open, u_pool, measured):
    need = pairs(measured - u_open)
    movement = pairs(u_pool - u_open)
    movement_ms = np.mean(movement ** 2)
    inner = np.mean(need * movement)
    along = movement * (inner / movement_ms) if movement_ms > 1e-16 else np.zeros_like(need)
    total, projected, outside = [np.mean(z ** 2) for z in (need, along, need - along)]
    np.testing.assert_allclose(total, projected + outside, atol=1e-12)
    return {"required_mse": total, "cut_movement_ms": movement_ms, "signed_inner": inner,
            "projected_mse": projected, "orthogonal_mse": outside,
            "moving_menu": float(movement_ms > 1e-16)}


def evaluate_menu(raw, saved, weights, plans, predict, system, held, first):
    routes = list(MENUS[first])
    tag = f"{system}_{held}_{first}"
    assert np.all(plans[routes, :2] == plans[first, :2])
    truth = raw[tag + "_truth"]
    area = raw[tag + "_area"][-1] - raw[tag + "_area"][4]
    own_cut = truth[4]
    pooled_cut = logsumexp(own_cut, axis=0) - np.log(len(routes))
    measured = truth[-1] - own_cut
    actual = logsumexp(truth[-1], axis=-1) - logsumexp(own_cut, axis=-1)
    age = weights[f"{system}_{held}_age"]
    residual = list(zip(weights[f"{system}_{held}_q"], weights[f"{system}_{held}_beta"]))
    open_path = saved[tag + "_0_feedback"]
    origin, open_cut = open_path[0, 0], open_path[4, 0]

    def replay(cuts):
        return np.stack([predict(origin, cut, plans[r], age, residual, "feedback")[-1] - cut
                         for r, cut in zip(routes, np.broadcast_to(cuts, own_cut.shape))])

    scores = {}
    for observed in (0, 1):
        for mode in METHODS:
            name = f"{mode}_{observed}"
            path = saved[f"{tag}_{observed}_{mode}"]
            np.testing.assert_allclose(path[:5], np.broadcast_to(path[:5, :1], path[:5].shape), atol=1e-9)
            # Observed archives store the pre-update open state in slot 4.
            start = pooled_cut if observed else path[4, 0]
            scores[name] = score(growth(start, path[-1] - start), actual, area)
    u_open = open_path[-1] - open_cut
    u_pool = saved[tag + "_1_feedback"][-1] - pooled_cut
    np.testing.assert_allclose(replay(open_cut), u_open, rtol=0, atol=2e-7)
    np.testing.assert_allclose(replay(pooled_cut), u_pool, rtol=0, atol=2e-7)
    u_own = replay(own_cut)
    assigned, own_error = decompose(open_cut, pooled_cut, own_cut, u_open, u_pool, u_own, measured, actual)
    direction = typed_direction(u_open, u_pool, measured)
    mass = logsumexp(open_cut)
    skipped = mass + log_mix(origin)
    scores["skip_0"] = score(growth(skipped, replay(skipped)), actual, area)
    swap_scores = []
    for donor in range(3):
        if donor == held:
            continue
        donor_origin = saved[f"{system}_{donor}_{first}_0_feedback"][0, 0]
        donor_cut = predict(donor_origin, None, plans[first], age, residual, "feedback")[4]
        swapped = mass + log_mix(donor_cut)
        swap_scores.append(score(growth(swapped, replay(swapped)), actual, area))
    scores["swap_0"] = mean_record(swap_scores)
    scores["zero_0"] = score(np.zeros(len(routes)), actual, area)
    count_diff, area_diff = pairs(actual), pairs(area)
    non_tied = (abs(count_diff) > 1e-10) & (abs(area_diff) > 1e-10)
    agree = (count_diff * area_diff > 0) & non_tied
    return {"scores": scores, "assignment": assigned, "own_cut_mse": own_error, "direction": direction,
            "area_agreement": float(agree.sum() / non_tied.sum()) if non_tied.any() else None,
            "non_tied_pairs": int(non_tied.sum()), "pairs": len(count_diff)}


def summarize(rows, historical):
    scores = {}
    for mode in rows[0]["scores"]:
        metrics = mean_record([r["scores"][mode] for r in rows])
        metrics["branch_rmse"] = metrics.pop("mse") ** .5
        if mode in historical:
            np.testing.assert_allclose(metrics["branch_rmse"], historical[mode]["branch"], rtol=0, atol=1e-10)
        scores[mode] = metrics
    assigned = mean_record([r["assignment"] for r in rows])
    open_mse = scores["feedback_0"]["branch_rmse"] ** 2
    np.testing.assert_allclose(sum(assigned.values()), open_mse, atol=1e-12)
    shares = {k: v / open_mse for k, v in assigned.items()}
    groups = {"common_cut": shares["readout_weight"] + shares["cut_dependent_rates"],
              "sister_cut_difference": shares["sister_cut_difference"], "conditional_suffix": shares["conditional_suffix"]}
    major = max(groups, key=groups.get)
    direction = mean_record([r["direction"] for r in rows])
    direction["orthogonal_fraction"] = direction["orthogonal_mse"] / direction["required_mse"]
    agreements = [r["area_agreement"] for r in rows if r["area_agreement"] is not None]
    return {"menus": len(rows), "pairs": sum(r["pairs"] for r in rows), "models": scores,
            "own_arm_cut_diagnostic_branch_rmse": np.mean([r["own_cut_mse"] for r in rows]) ** .5,
            "signed_mse_assignment": assigned, "signed_mse_shares": shares,
            "largest_majority_group": major if groups[major] > .5 else "mixed",
            "typed_secant": direction, "count_area_sign_agreement": float(np.mean(agreements)) if agreements else None,
            "menus_with_non_tied_readouts": len(agreements), "non_tied_readout_pairs": sum(r["non_tied_pairs"] for r in rows)}


def run(runs, out):
    from composition import schedules
    from functional_residual import predict

    for filename, expected in FILES.items():
        if hashlib.sha256((runs / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input checksum mismatch for {filename}")
    models = runs / "functional_residual"
    historical = json.loads((models / "summary.json").read_text())
    results = {}
    with (np.load(runs / "functional_snapshot/predictions.npz", allow_pickle=False) as raw,
          np.load(models / "predictions.npz", allow_pickle=False) as saved,
          np.load(models / "weights.npz", allow_pickle=False) as weights):
        selected = {f"{s}_{h}_{m}_truth" for s, starts in SYSTEMS.items() for h in range(3) for m in starts}
        if {k for k in raw.files if k.endswith("_truth")} != selected:
            raise ValueError("The archived menu support differs from the protocol")
        for system, starts in SYSTEMS.items():
            rows = [evaluate_menu(raw, saved, weights, schedules(), predict, system, held, first)
                    for held in range(3) for first in starts]
            results[system] = summarize(rows, historical[system])
    report = {"source_sha256": FILES, "systems": results}
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Parent of the archived functional run folders")
    parser.add_argument("--out", type=Path, required=True, help="Aggregate JSON file")
    args = parser.parse_args()
    run(args.runs, args.out)
