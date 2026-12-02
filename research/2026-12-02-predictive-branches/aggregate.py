"""Rebuild pooled LARRY scores and replay all development decisions from the input panels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dynamics import DEFAULT, PROPOSALS, SharedTransition
from matched import predict_arms
from verify import BASELINES, TAGS, arm_difference, close, compare_score, exact, load, rmse, score


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def pooled(errors, references):
    per_clone = np.concatenate([rmse(error) for error in errors])
    size = sum(error.size for error in errors)
    macro = float(per_clone.mean())
    centered_mse = sum(float(np.sum((error - error.mean(axis=0))**2)) for error in errors) / size
    centered_ref = sum(float(np.sum((truth - truth.mean(axis=0))**2)) for truth in references) / size
    centered = float(np.sqrt(centered_mse))
    return dict(rmse=macro, centered=centered, objective=0.5 * (macro + centered),
                centered_skill=1 - centered_mse / centered_ref if centered_ref else None)


def paired_comparison(differences, clones):
    rng = np.random.default_rng(1723)
    delta = np.concatenate(differences)
    replicate = sum(change[rng.integers(0, len(change), (4000, len(change)))].sum(axis=1)
                    for change in differences if len(change)) / len(delta)
    return dict(mean=float(delta.mean()), ci95=np.quantile(replicate, [.025, .975]).tolist(),
                better=int(np.sum(delta < -1e-10)), worse=int(np.sum(delta > 1e-10)),
                tied=int(np.sum(np.abs(delta) <= 1e-10)),
                clone=np.concatenate(clones).tolist(), clone_deltas=delta.tolist())


def paired_stats(predictions, truth, clones, base="open"):
    metrics, errors = {}, {}
    for name, values in predictions.items():
        errors[name] = [np.asarray(value, dtype=np.float64) - target
                        for value, target in zip(values, truth, strict=True)]
        metrics[name] = pooled(errors[name], truth)
    comparisons = {f"{base}_minus_{name}": paired_comparison(
        [rmse(left) - rmse(right) for left, right in zip(errors[base], error, strict=True)], clones)
        for name, error in errors.items() if name != base}
    return dict(clones=sum(len(fold) for fold in clones), metrics=metrics, comparisons=comparisons)


def swap_stats(predictions, references, clones):
    wrong, own, labels = [], [], []
    for values, truth, ids in zip(predictions, references, clones, strict=True):
        count = len(truth)
        if count < 2:
            continue
        costs = rmse(values - truth[:, None])
        own.append(costs.diagonal())
        wrong.append(costs[~np.eye(count, dtype=bool)].reshape(count, count - 1).mean(axis=1))
        labels.append(ids)
    return dict(own=float(np.concatenate(own).mean()), wrong=float(np.concatenate(wrong).mean()),
                own_minus_wrong=paired_comparison([left - right for left, right in zip(own, wrong, strict=True)], labels))


def summarize(blocks):
    all_truth = [block["truth"] for block in blocks]
    all_clones = [block["clone"] for block in blocks]
    full = [block["full"] for block in blocks]
    full_truth = [values[mask] for values, mask in zip(all_truth, full, strict=True)]
    full_clones = [values[mask] for values, mask in zip(all_clones, full, strict=True)]
    names = {"open": "pred", "initial": "initial", "reencoded": "reencoded",
             "initial_reencoded": "initial_reencoded", **{name: "base_" + name for name in BASELINES}}
    all_models = {name: [block[key] for block in blocks] for name, key in names.items()}
    complete_models = {name: [values[mask] for values, mask in zip(items, full, strict=True)]
                       for name, items in all_models.items()}
    complete_models.update({name: [block[name] for block in blocks] for name in ("restart", "initial_restart")})
    paired = paired_stats(all_models, all_truth, all_clones)
    complete = paired_stats(complete_models, full_truth, full_clones)

    mid = {}
    for name in ("mid", "initial_mid"):
        error = [block[name][block["full"]] - block["observed_mid"] for block in blocks]
        arm_error = np.concatenate([rmse(values) for values in error])
        branch_error = np.concatenate([rmse(arm_difference(values)) for values in error])
        mid[name] = dict(rmse=float(arm_error.mean()), arm_rmse=arm_error.mean(axis=0).tolist(),
                         contrast_rmse=float(branch_error.mean()))
    d6 = {name: np.concatenate([rmse(block[name] - block["observed_arms"])
                               for block in blocks]).mean(axis=0).tolist()
          for name in ("arms", "initial_arms")}
    swap_results = {}
    for prefix in ("", "initial_"):
        for name in ("swap", "anchor_swap", "restart_swap"):
            key = prefix + name
            truth, ids = (full_truth, full_clones) if name == "restart_swap" else (all_truth, all_clones)
            swap_results[key] = swap_stats([block[key] for block in blocks], truth, ids)
    matched = paired_stats({name: [block["matched"][name] for block in blocks]
                            for name in ("rollout", "direct", "main_open")}, all_truth, all_clones, base="rollout")
    return dict(paired=paired, complete=complete, d4=mid, d6_arm_rmse=d6, swaps=swap_results, matched=matched)


def rebuild_development(panel, held_out, tag, archive, frozen, seed, threshold):
    dev_rows = np.flatnonzero(held_out["dev"] & (panel["count"][:, [0, 3, 4]] > 0).all(axis=1))
    truth = arm_difference(panel["x"][dev_rows, 3:5])
    best_round, best_objective, config = None, None, {}
    short = []
    for index, ((proposal, patch), record) in enumerate(zip([("initial", DEFAULT), *PROPOSALS],
                                                            frozen["rounds"], strict=True)):
        label = f"{tag} round {index}"
        exact((record["round"], record["proposal"], record["parent_round"]), (index, proposal, best_round), label)
        expected_config = {**config, **patch}
        if record["patch"] != patch or record["config"] != expected_config:
            raise ValueError(label + " differs from the frozen proposal sequence")
        weights = archive / record["weights"]
        prediction_file = archive / record["development"]
        exact(digest(weights), record["weights_sha256"], label + " weight SHA-256")
        exact(digest(prediction_file), record["development_sha256"], label + " prediction SHA-256")
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        if checkpoint["config"] != expected_config or checkpoint["seed"] != seed:
            raise ValueError(label + " checkpoint metadata differs")
        if not all(torch.isfinite(value).all().item() for value in checkpoint["state_dict"].values()):
            raise ValueError(label + " contains non-finite weights")
        predictions = load(prediction_file)
        exact(predictions["row"], dev_rows, label + " dev rows")
        close(predictions["truth"], truth, label + " reconstructed dev truth")
        weights_state = checkpoint["state_dict"]
        model = SharedTransition(expected_config, weights_state["center"], weights_state["axes"])
        model.load_state_dict(weights_state)
        close(predict_arms(model.eval(), panel["x"][dev_rows, 0], direct=False), predictions["arms"],
              label + " restored weights reproduce development endpoints")
        predicted = arm_difference(predictions["arms"])
        close(predicted, predictions["pred"], label + " predicted contrast")
        metrics = score(predicted, truth)
        compare_score(metrics, record["metrics"], label)
        objective = metrics["objective"]
        gain = None if best_objective is None else best_objective - objective
        if gain is None:
            exact(record["gain"], None, label + " initial gain")
        else:
            close(gain, record["gain"], label + " gain")
        accepted = gain is None or gain >= threshold
        exact(accepted, record["accepted"], label + " acceptance")
        short.append(dict(round=index, proposal=proposal, parent_round=best_round, accepted=accepted,
                          gain=gain, **metrics, weights_sha256=record["weights_sha256"]))
        if accepted:
            best_round, best_objective, config = index, objective, expected_config
    exact(best_round, frozen["selected_round"], tag + " selected round")
    return dict(selected_round=best_round, accepted_rounds=[item["round"] for item in short
                                                           if item["accepted"] and item["round"]], rounds=short)


def read_fold(tag, panel, recorded, matched, matched_record):
    block = load(recorded / f"{tag}.npz")
    x, rows = panel["x"], block["row"]
    truth = arm_difference(x[rows, 3:5])
    close(block["truth"], truth, tag + " held-out truth")
    block.update(truth=truth, clone=panel["clone"][rows], observed_arms=x[rows, 3:5],
                 observed_mid=x[rows[block["full"]], 1:3])
    matched_predictions = load(matched / f"{tag}.npz")
    exact(matched_predictions["row"], rows, tag + " same matched evaluation rows")
    exact(matched_predictions["clone"], block["clone"], tag + " same matched clones")
    close(matched_predictions["truth"], truth, tag + " matched truth")
    close(matched_predictions["main_open"], block["pred"], tag + " same original open predictions")
    for name, expected in matched_record["sha256"].items():
        exact(digest(matched / name), expected, tag + " matched artifact hash")
    for name in ("rollout", "direct"):
        close(arm_difference(matched_predictions[name + "_arms"]), matched_predictions[name],
              tag + " matched contrast reconstructed from arms")
    block["matched"] = matched_predictions
    return block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--matched", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)

    old, fresh = load(args.historical), load(args.panel)
    freeze_path = args.results / "freeze.json"
    frozen = read_json(freeze_path)
    matched = read_json(args.matched / "matched.json")
    exact(digest(freeze_path), matched["main_freeze_sha256"], "matched comparison source freeze hash")
    blocks, rounds = {}, {}
    for tag in TAGS:
        panel = old if tag == "historical" else fresh
        blocks[tag] = read_fold(tag, panel, args.results, args.matched, matched["panels"][tag])
        rounds[tag] = rebuild_development(panel, blocks[tag], tag, args.results, frozen["panels"][tag],
                                          frozen["seed"], frozen["min_gain"])

    oof = [blocks[tag] for tag in TAGS[1:]]
    paired = (fresh["count"][:, [0, 3, 4]] > 0).all(axis=1)
    exact(np.sort(np.concatenate([block["clone"] for block in oof])), np.sort(fresh["clone"][paired]),
          "one out-of-fold prediction for every paired clone")
    aggregate = {tag: summarize([block]) for tag, block in blocks.items()}
    aggregate["oof"] = summarize(oof)
    for name, reference in matched["oof"].items():
        compare_score(aggregate["oof"]["matched"]["metrics"][name], reference, "aggregated matched " + name)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "aggregate.json", aggregate)
    weights = sum(len(group["rounds"]) for group in rounds.values())
    exact(weights, 105, "all five initial proposals and 100 development proposal weights")
    write_json(args.out / "rounds.json", dict(weights_verified=weights, min_gain=frozen["min_gain"], panels=rounds))
    print(json.dumps(dict(weights_verified=weights, oof_clones=aggregate["oof"]["paired"]["clones"])))


if __name__ == "__main__":
    main()
