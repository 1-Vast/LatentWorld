"""Calibrate direct/ODE fusion from nested group-held-out rollout forecasts."""

import argparse
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from field import SEEDS, Settings, baseline, digest, direct, dump, fit_model, measures, split_panel


MODES = ("joint", "independent")
FOLDS = (0, 1, 2, 3)
BEST_DIRECT = {"Cuomo": "direct_ridge", "Jerber": "direct_krr"}
ARMS = ("direct_ridge", "direct_krr", "stage_mean", "pure_joint", "pure_independent",
        "fusion_joint", "fusion_independent")


def assign_folds(groups):
    ordered = sorted(set(groups), key=lambda name: sha256(name.encode()).digest())
    mapping = {name: index % len(FOLDS) for index, name in enumerate(ordered)}
    assignments = np.array([mapping[name] for name in groups])
    assert set(assignments) == set(FOLDS)
    return assignments


def convex_weight(anchor, moved, target, groups):
    difference = moved - anchor
    residual = target - anchor
    numerators, denominators = [], []
    for name in np.unique(groups):
        inside = groups == name
        numerators.append(np.mean(difference[inside] * residual[inside]))
        denominators.append(np.mean(difference[inside] ** 2))
    numerator = float(np.mean(numerators))
    denominator = float(np.mean(denominators))
    weight = float(np.clip(numerator / denominator, 0., 1.)) if denominator > 0 else 0.
    return weight, {"numerator": numerator, "denominator": denominator}


@torch.no_grad()
def path(models, initial, anchor, weights):
    state = initial
    outputs, moved = [], []
    for index, weight in enumerate(weights):
        tensor = torch.as_tensor(state, dtype=torch.float32)
        stage = torch.full((len(state),), index, dtype=torch.long)
        forecast = torch.stack([model.step(tensor, stage) for model in models]).mean(0).cpu().numpy()
        state = (1. - weight) * anchor[:, index] + weight * forecast
        outputs.append(state)
        moved.append(forecast)
    return np.stack(outputs, axis=1), np.stack(moved, axis=1)


def calibrate(train, groups, folds, name, settings, epochs, ridge):
    """Each queried fold is absent from both component fits and its feedback weights."""
    steps = train.shape[1] - 1
    initial = train[:, 0]
    target = train[:, 1:]
    fitting = []

    @lru_cache
    def fit(block):
        included = np.isin(folds, block)
        models = []
        for seed in SEEDS:
            model, timing = fit_model(train[included], name, settings, seed, epochs, torch.device("cpu"))
            models.append(model)
            fitting.append({"fitting_folds": list(block), **timing})
        return models

    @lru_cache
    def held_weight(block, horizon):
        if horizon == 0:
            return (), (), ()
        assert len(block) > horizon
        anchor = np.empty((len(train), *target.shape[1:]))
        moved = np.empty_like(anchor)
        previous = []
        for excluded in block:
            inside = tuple(number for number in block if number != excluded)
            valid = folds == excluded
            fitted = np.isin(folds, inside)
            prior, _, _ = held_weight(inside, horizon - 1)
            model = fit(inside)
            anchor[valid] = direct(train[fitted], initial[valid], ridge, kernel=False)
            _, partial = path(model, initial[valid], anchor[valid], (*prior, 0.))
            moved[valid, horizon - 1] = partial[:, -1]
            previous.append({"queried_fold": excluded, "preceding_weights": prior})
        keep = np.isin(folds, block)
        current, moments = convex_weight(anchor[keep, horizon - 1], moved[keep, horizon - 1],
                                         target[keep, horizon - 1], groups[keep])
        prefix, logs, arrays = held_weight(block, horizon - 1)
        log = {"step": horizon, "weight": current, **moments, "conditioning": previous}
        return (*prefix, current), (*logs, log), (*arrays, (anchor, moved[:, horizon - 1].copy()))

    weights, records, evidence = held_weight(FOLDS, steps)
    models = fit(FOLDS)
    anchor = evidence[0][0]
    for now, _ in evidence[1:]:
        np.testing.assert_array_equal(now, anchor)
    moved = np.stack([candidate for _, candidate in evidence], axis=1)
    return models, weights, records, fitting, anchor, moved


def evaluate(panel, name, development):
    history, units, genes, labels, fit, dev, held = split_panel(panel, name)
    training = fit | dev
    train, train_labels = history[training], labels[training]
    folds = assign_folds(train_labels)
    initial, target, groups = history[held, 0], history[held, 1:], units[held]
    selected = development["selected"]
    initial_settings = Settings(**development["candidates"][selected]["settings"])
    ridge = development["baseline_selection"][name]["direct_ridge"]["ridge"]
    kernel_ridge = development["baseline_selection"][name]["direct_krr"]["ridge"]
    anchor = direct(train, initial, ridge, kernel=False)
    scores = {
        "direct_ridge": anchor,
        "direct_krr": direct(train, initial, kernel_ridge, kernel=True),
        "stage_mean": baseline("stage_mean", 1., train, initial),
    }
    arrays = dict(initial=initial, actual=target, groups=groups, genes=genes, test_rows=np.flatnonzero(held),
                  training_rows=np.flatnonzero(training), training_groups=train_labels, training_folds=folds,
                  training_actual=train[:, 1:])
    fitted = {}
    for mode in MODES:
        settings = replace(initial_settings, coupling=mode)
        models, weights, logs, fits, input_anchor, input_moved = calibrate(
            train, train_labels, folds, name, settings, development["epochs"], ridge)
        scores[f"fusion_{mode}"], arrays[f"feedback_{mode}"] = path(models, initial, anchor, weights)
        scores[f"pure_{mode}"], _ = path(models, initial, anchor, np.ones(len(weights)))
        for step, weight in enumerate(weights):
            if weight == 0:
                np.testing.assert_array_equal(scores[f"fusion_{mode}"][:, step], anchor[:, step])
        changed = history.copy()
        changed[held, 1:] = np.roll(target, 1, axis=0)
        for alternative in (changed[held], np.concatenate((initial[:, None], np.full_like(target, 1e8)), axis=1)):
            alternative_anchor = direct(train, alternative[:, 0], ridge, kernel=False)
            replay, _ = path(models, alternative[:, 0], alternative_anchor, weights)
            np.testing.assert_array_equal(replay, scores[f"fusion_{mode}"])
        arrays[f"oof_anchor_{mode}"] = input_anchor
        arrays[f"oof_feedback_{mode}"] = input_moved
        fitted[mode] = {"weights": weights, "weight_fits": logs, "optimization": fits,
                        "test_target_replacement_and_permutation_invariant": True}
        print(json.dumps({"dataset": name, "coupling": mode, "weights": weights}), flush=True)
    result = {"input_sha256": digest(panel), "ridge": ridge, "kernel_ridge": kernel_ridge,
              "existing_direct": BEST_DIRECT[name], "modes": fitted,
              "scores": {arm: measures(scores[arm], target, groups) for arm in ARMS}}
    return result, {**arrays, **scores}


def verify(receipt):
    result = json.loads(receipt.read_text(encoding="utf-8"))
    archive = receipt.parent / "predictions.npz"
    assert digest(archive) == result["prediction_sha256"]
    with np.load(archive, allow_pickle=False) as saved:
        for name, dataset in result["datasets"].items():
            actual, groups = saved[f"{name}_actual"], saved[f"{name}_groups"]
            intake = saved[f"{name}_training_actual"]
            training_groups = saved[f"{name}_training_groups"]
            for arm, entry in dataset["scores"].items():
                replay = measures(saved[f"{name}_{arm}"], actual, groups)
                np.testing.assert_allclose(replay["by_step"], entry["by_step"], rtol=0, atol=1e-12)
                for group in replay["by_group"]:
                    np.testing.assert_allclose(replay["by_group"][group], entry["by_group"][group],
                                               rtol=0, atol=1e-12)
            for mode, control in dataset["modes"].items():
                anchor, moved = saved[f"{name}_oof_anchor_{mode}"], saved[f"{name}_oof_feedback_{mode}"]
                predicted = saved[f"{name}_fusion_{mode}"]
                direct_test, moved_test = saved[f"{name}_direct_ridge"], saved[f"{name}_feedback_{mode}"]
                for step, weight in enumerate(control["weights"]):
                    replay, _ = convex_weight(anchor[:, step], moved[:, step], intake[:, step], training_groups)
                    np.testing.assert_allclose(replay, weight, rtol=0, atol=1e-12)
                    np.testing.assert_array_equal((1-weight)*direct_test[:, step] + weight*moved_test[:, step],
                                                  predicted[:, step])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cuomo", "jerber", "verify"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--development", type=Path, default=HERE.parent / "results/development.json")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        print(f"Verified {args.verify}", flush=True)
        return
    if not all((args.cuomo, args.jerber)):
        parser.error("supply --cuomo and --jerber")
    torch.set_num_threads(1)
    development = json.loads(args.development.read_text(encoding="utf-8"))
    assert development["seeds"] == list(SEEDS)
    assert development["selected"] == "I9"
    assert development["fingerprints"]["panels"] == {
        name: digest(getattr(args, name)) for name in ("cuomo", "jerber")}
    args.out.mkdir(exist_ok=True, parents=True)
    datasets, arrays = {}, {}
    for name in ("Cuomo", "Jerber"):
        datasets[name], prepared = evaluate(getattr(args, name.lower()), name, development)
        arrays.update({f"{name}_{key}": value for key, value in prepared.items()})
    prediction_path = args.out / "predictions.npz"
    np.savez_compressed(prediction_path, **arrays)
    result = {"mode": "exploratory_nested_group_oof_convex_fusion", "epochs": development["epochs"],
              "seeds": SEEDS, "development_sha256": digest(args.development), "code_sha256": digest(Path(__file__)),
              "prediction_sha256": digest(prediction_path), "datasets": datasets}
    receipt = args.out / "scores.json"
    dump(receipt, result)
    verify(receipt)
    print(json.dumps({name: {key: row["by_step"] for key, row in dataset["scores"].items()}
                      for name, dataset in datasets.items()}), flush=True)


if __name__ == "__main__":
    main()
