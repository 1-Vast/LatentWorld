"""Compare the same fitted backbone with and without intermediate rollout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dynamics import SharedTransition, fit_model
from verify import TAGS, arm_difference, close, load, rmse, score


def predict_arms(model, source, direct):
    with torch.inference_mode():
        observed = torch.as_tensor(source, dtype=model.center.dtype)
        state = model.encode(observed, 0)
        endpoints = []
        for arm in (0, 1):
            middle = state if direct else model.step(state, arm, 0)
            endpoints.append(model.decode(model.step(middle, arm, 1), 3 + arm))
        return torch.stack(endpoints, dim=1).numpy().astype(np.float64)


def evaluate(saved):
    truth = saved["truth"]
    names = ("rollout", "direct", "main_open")
    for name in names[:2]:
        close(saved[name], arm_difference(saved[name + "_arms"]), name + " from saved arm predictions")
    return {name: score(saved[name], truth) for name in names}


def combined(folds, name):
    error = [np.asarray(fold[name], dtype=np.float64) - fold["truth"] for fold in folds]
    macro = float(np.concatenate([rmse(item) for item in error]).mean())
    centered = float(np.sqrt(sum(np.sum((item - item.mean(0))**2) for item in error) /
                             sum(item.size for item in error)))
    return {"rmse": macro, "centered": centered, "objective": 0.5 * (macro + centered)}


def comparison(folds):
    error = np.concatenate([rmse(fold["rollout"] - fold["truth"]) -
                            rmse(fold["direct"] - fold["truth"]) for fold in folds])
    return {
        "clones": int(len(error)),
        "rollout_minus_direct_rmse": float(error.mean()),
        "rollout_better_clones": int(np.sum(error < 0)),
        "direct_better_clones": int(np.sum(error > 0)),
    }


def run_fold(tag, panel, main_predictions, main_report, selection, output, seed):
    selected_round = selection["selected_round"]
    chosen = next(record for record in selection["rounds"] if record["round"] == selected_round)
    config = dict(chosen["config"], terminal=1.0, contrast=1.0)
    rows, train = main_predictions["row"], main_predictions["train"]
    x, n = panel["x"], panel["count"]
    truth = arm_difference(x[rows, 3:5])
    close(truth, main_predictions["truth"], tag + " main test labels from the expression matrix")
    saved = dict(row=rows, clone=panel["clone"][rows], truth=truth, main_open=main_predictions["pred"])
    checksums = {}
    x_train = torch.as_tensor(x[train], dtype=torch.float32)
    count_train = torch.as_tensor(n[train], dtype=torch.float32)
    for name, direct in (("rollout", False), ("direct", True)):
        model = fit_model(x_train, count_train, config, seed=seed, direct=direct)
        arms = predict_arms(model, x[rows, 0], direct)
        path = output / f"{tag}-{name}.pt"
        torch.save(dict(config=config, seed=seed, direct=direct, weights=model.state_dict()), path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        weights = checkpoint["weights"]
        reloaded = SharedTransition(checkpoint["config"], weights["center"], weights["axes"])
        reloaded.load_state_dict(weights)
        close(predict_arms(reloaded.eval(), x[rows, 0], direct), arms, tag + " reloaded " + name)
        saved[name + "_arms"] = arms
        saved[name] = arm_difference(arms)
        checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    pred_path = output / f"{tag}.npz"
    np.savez_compressed(pred_path, **saved)
    checksums[pred_path.name] = hashlib.sha256(pred_path.read_bytes()).hexdigest()
    replay = load(pred_path)
    scores = evaluate(replay)
    for key in ("rmse", "centered", "objective"):
        close(scores["main_open"][key], main_report["models"]["open"][key], tag + " main open " + key)
    return replay, dict(selected_round=selected_round, config=config, seed=seed, scores=scores,
                        comparison=comparison([replay]), sha256=checksums)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.out.resolve() == args.results.resolve():
        raise ValueError("Evaluation outputs and the source result archive must use separate directories")
    reports = json.loads((args.results / "scores.json").read_bytes())["panels"]
    freeze_path = args.results / "freeze.json"
    frozen = json.loads(freeze_path.read_bytes())
    old, fresh = load(args.historical), load(args.panel)
    folds, panels = {}, {}
    for tag in TAGS:
        folds[tag], panels[tag] = run_fold(tag, old if tag == "historical" else fresh,
                                           load(args.results / f"{tag}.npz"), reports[tag], frozen["panels"][tag],
                                           args.out, frozen["seed"])
    oof = [folds[tag] for tag in TAGS[1:]]
    oof_clones = np.concatenate([fold["clone"] for fold in oof])
    if len(oof_clones) != len(np.unique(oof_clones)):
        raise ValueError("Repeated OOF clone in matched comparison")
    aggregate = {name: combined(oof, name) for name in ("rollout", "direct", "main_open")}
    result = {"panels": panels, "oof": aggregate, "oof_comparison": comparison(oof),
              "main_freeze_sha256": hashlib.sha256(freeze_path.read_bytes()).hexdigest()}
    (args.out / "matched.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["oof"]))


if __name__ == "__main__":
    main()
