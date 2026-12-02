"""Apply I1–I10 successively, then score the frozen model and matched control."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from field import BATCHES, SEEDS, Settings, baseline, digest, dump, fingerprints
from field import fit_model, loaded_panels, measures, predict


CHANGES = {label: update for batch in BATCHES for label, update in batch.items()}
BASELINES = ("direct_ridge", "direct_krr", "stage_mean")
EPOCHS = 90


def fit_ensemble(history, name, settings):
    fitted = [fit_model(history, name, settings, seed, EPOCHS, torch.device("cpu")) for seed in SEEDS]
    return [model for model, _ in fitted], [trace for _, trace in fitted]


def develop(panels, inputs, out):
    outcomes = {}
    arrays = {}

    def evaluate(label, settings):
        rows = {}
        for name, panel in panels.items():
            history, unit, _, grouping, fit, dev, _ = panel
            groups = (grouping if name == "Cuomo" else unit)[dev]
            held = history[dev]
            models, trace = fit_ensemble(history[fit], name, settings)
            estimate = predict(models, held[:, 0], held.shape[1] - 1)
            rows[name] = {**measures(estimate, held[:, 1:], groups), "training": trace}
            arrays[f"{name}_{label}"] = estimate
            arrays[f"{name}_actual"] = held[:, 1:]
            arrays[f"{name}_groups"] = groups
            arrays[f"{name}_rows"] = np.flatnonzero(dev)
        entry = {"settings": asdict(settings), "datasets": rows}
        outcomes[label] = entry
        return entry

    active = "M1"
    evaluate(active, Settings())
    normalizer = {name: row["mean"] for name, row in outcomes[active]["datasets"].items()}

    def objective(record):
        return float(np.mean([item["mean"] / normalizer[name] for name, item in record["datasets"].items()]))

    rounds = []
    for label, change in CHANGES.items():
        parent = active
        settings = Settings(**outcomes[parent]["settings"])
        candidate = evaluate(label, replace(settings, **change))
        before, after = objective(outcomes[parent]), objective(candidate)
        accepted = after < before
        if accepted:
            active = label
        rounds.append({"round": label, "parent": parent, "change": change, "parent_settings": asdict(settings),
                       "candidate_settings": candidate["settings"], "parent_objective": before,
                       "candidate_objective": after, "accepted": accepted, "next": active})
        print(json.dumps(rounds[-1]), flush=True)
    archive = out / "development_predictions.npz"
    np.savez_compressed(archive, **arrays)
    receipt = {"code_sha256": digest(Path(__file__)), "fingerprints": inputs,
               "normalizer": normalizer, "epochs": EPOCHS, "seeds": SEEDS,
               "selected": active, "rounds": rounds, "candidates": outcomes,
               "archive_sha256": digest(archive)}
    dump(out / "development.json", receipt)


def score_final(panels, inputs, baseline_plan, out):
    development = json.loads((out / "development.json").read_text(encoding="utf-8"))
    assert development["code_sha256"] == digest(Path(__file__))
    assert development["fingerprints"] == inputs
    assert baseline_plan["fingerprints"] == inputs
    verify_development(out, development)
    selected = development["selected"]
    settings = Settings(**development["candidates"][selected]["settings"])
    outcomes, arrays = {}, {}
    for name, panel in panels.items():
        history, unit, genes, _, fit, dev, test = panel
        train, measured = history[fit | dev], history[test]
        initial, actual, group = measured[:, 0], measured[:, 1:], unit[test]
        predictions = {}
        receipts = {}
        for arm, model_settings in (("joint", settings), ("independent", replace(settings, coupling="independent"))):
            models, receipts[arm] = fit_ensemble(train, name, model_settings)
            predictions[arm] = predict(models, initial, actual.shape[1])
        for arm in BASELINES:
            strength = baseline_plan["baseline_selection"][name][arm]["ridge"]
            predictions[arm] = baseline(arm, strength, train, initial)
        arrays.update({f"{name}_{label}": value for label, value in dict(
            **predictions, actual=actual, groups=group, initial=initial, genes=genes,
            test_rows=np.flatnonzero(test), fit_rows=np.flatnonzero(fit | dev)).items()})
        outcomes[name] = {"scores": {arm: measures(estimate, actual, group)
                                     for arm, estimate in predictions.items()}, "training": receipts}
    archive = out / "predictions.npz"
    np.savez_compressed(archive, **arrays)
    result = {"selected": selected, "settings": asdict(settings), "device": "cpu", "datasets": outcomes,
              "development_sha256": digest(out / "development.json"), "archive_sha256": digest(archive)}
    dump(out / "scores.json", result)
    verify(out)
    print(json.dumps({name: {arm: score["by_step"] for arm, score in result["scores"].items()}
                      for name, result in outcomes.items()}), flush=True)


def replay_metrics(expected, predicted, actual, groups):
    errors = np.linalg.norm(predicted - actual, axis=2) / np.sqrt(actual.shape[2])
    replay = {str(group): errors[groups == group].mean(0) for group in np.unique(groups)}
    assert replay.keys() == expected["by_group"].keys()
    for group, values in replay.items():
        np.testing.assert_allclose(values, expected["by_group"][group], rtol=0, atol=1e-12)
    by_step = np.mean(list(replay.values()), axis=0)
    np.testing.assert_allclose(by_step, expected["by_step"], rtol=0, atol=1e-12)
    calculated = float(by_step.mean())
    np.testing.assert_allclose(calculated, expected["mean"], rtol=0, atol=1e-12)
    return calculated


def verify_development(out, receipt):
    archive = out / "development_predictions.npz"
    assert digest(archive) == receipt["archive_sha256"]
    metrics = {}
    with np.load(archive, allow_pickle=False) as stored:
        for label, entry in receipt["candidates"].items():
            metrics[label] = {name: replay_metrics(score, stored[f"{name}_{label}"], stored[f"{name}_actual"],
                                                   stored[f"{name}_groups"])
                              for name, score in entry["datasets"].items()}
    objectives = {label: float(np.mean([value / metrics["M1"][name] for name, value in values.items()]))
                  for label, values in metrics.items()}
    parent = "M1"
    assert [row["round"] for row in receipt["rounds"]] == list(CHANGES)
    for row in receipt["rounds"]:
        label = row["round"]
        assert row["parent"] == parent
        assert row["parent_settings"] == receipt["candidates"][parent]["settings"]
        assert row["candidate_settings"] == {**row["parent_settings"], **CHANGES[label]}
        np.testing.assert_allclose([row["parent_objective"], row["candidate_objective"]],
                                   [objectives[parent], objectives[label]], rtol=0, atol=1e-12)
        accepted = objectives[label] < objectives[parent]
        assert row["accepted"] == accepted
        parent = label if accepted else parent
        assert row["next"] == parent
    assert parent == receipt["selected"]


def verify(out):
    development = out / "development.json"
    receipt = json.loads(development.read_text(encoding="utf-8"))
    verify_development(out, receipt)
    recorded = json.loads((out / "scores.json").read_text(encoding="utf-8"))
    assert recorded["development_sha256"] == digest(development)
    assert recorded["selected"] == receipt["selected"]
    archive = out / "predictions.npz"
    assert digest(archive) == recorded["archive_sha256"]
    with np.load(archive, allow_pickle=False) as stored:
        for name, entry in recorded["datasets"].items():
            for label, score in entry["scores"].items():
                replay_metrics(score, stored[f"{name}_{label}"], stored[f"{name}_actual"], stored[f"{name}_groups"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuomo", type=Path)
    parser.add_argument("--jerber", type=Path)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--stage", choices=("develop", "score", "verify"), required=True)
    args = parser.parse_args()
    if args.stage == "verify":
        verify(args.out)
        print(f"Verified sequential development and final scores in {args.out}", flush=True)
        return
    if args.cuomo is None or args.jerber is None:
        parser.error("supply --cuomo and --jerber")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    inputs = fingerprints(args)
    panels = loaded_panels(args)
    if args.stage == "develop":
        develop(panels, inputs, args.out)
    else:
        original = HERE.parent / "results/development.json"
        score_final(panels, inputs, json.loads(original.read_text(encoding="utf-8")), args.out)


if __name__ == "__main__":
    main()
