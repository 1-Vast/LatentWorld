"""Test whether RNA-derived stage progress retains future-expression information."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from field import split_panel


ARMS = ("known_stage", "known_stage_rna", "known_stage_progress")
RIDGE = 1.


def normalize(train, query):
    center = train.mean(0)
    scale = train.std(0).clip(min=.05)
    return (train - center) / scale, (query - center) / scale


def ridge(train, target, query):
    center = target.mean(0)
    gram = train @ train.T
    fitted = np.linalg.solve(gram + RIDGE * np.eye(len(train)), target - center)
    return center + (query @ train.T) @ fitted


def progress(train, query):
    stages, genes = train.shape[1:]
    source = train.reshape(-1, genes)
    x, y = normalize(source, query.reshape(-1, genes))
    labels = np.tile(np.linspace(0, 1, stages), len(train))
    return ridge(x, labels, y).reshape(query.shape[:-1])


def predict(train, source_stage, target_stage, held_source):
    source, target = train[:, source_stage], train[:, target_stage]
    train_progress = progress(train, source)[:, None]
    held_progress = progress(train, held_source)[:, None]
    estimates = {"known_stage": np.broadcast_to(target.mean(0), held_source.shape)}
    for name, reference, query in (("known_stage_rna", source, held_source),
                                   ("known_stage_progress", train_progress, held_progress)):
        x, y = normalize(reference, query)
        normalization = np.sqrt(x.shape[1])
        estimates[name] = ridge(x / normalization, target, y / normalization)
    return estimates, held_progress.ravel()


def ordered(first, second):
    delta = second - first
    return float(np.mean((delta > 0) + .5 * (delta == 0)))


def rank_scores(values, groups):
    phases = values.shape[1]
    pairs = [(a, b) for a in range(phases) for b in range(a+1, phases)]
    result = {}
    for group in np.unique(groups):
        local = values[groups == group]
        result[str(group)] = {
            "cross_stage_concordance": float(np.mean(
                [ordered(local[:, a, None], local[None, :, b]) for a, b in pairs])),
            "within_history_concordance": float(np.mean([ordered(local[:, a], local[:, b]) for a, b in pairs])),
            "normalized_stage_mae": float(np.abs(local - np.linspace(0, 1, phases)).mean()),
            "score_by_stage": local.mean(0).tolist(),
        }
    return result


def score(actual, estimates, groups):
    result = {}
    for name in ARMS:
        differences = np.sqrt(np.square(estimates[name] - actual).mean(1))
        by_group = {str(group): float(differences[groups == group].mean()) for group in np.unique(groups)}
        result[name] = {"by_group": by_group, "macro": float(np.mean(list(by_group.values())))}
    return result


def evaluate(panel, name):
    history, unit, genes, _, training, development, test = split_panel(panel, name)
    train, held, groups = history[training | development], history[test], unit[test]
    time_scores = progress(train, held)
    data = {"group": groups, "genes": genes, "test_rows": np.flatnonzero(test),
            "held_state": held, "stage_progress": time_scores}
    ranking = rank_scores(time_scores, groups)
    tests = {}
    rng = np.random.default_rng(233)
    for start in range(held.shape[1]-1):
        for finish in range(start+1, held.shape[1]):
            key = f"{start}_{finish}"
            estimates, held_progress = predict(train, start, finish, held[:, start])
            for changed_target in (held[rng.permutation(len(held)), finish], np.full_like(held[:, finish], 1e8)):
                changed = held.copy()
                changed[:, finish] = changed_target
                replay, replay_progress = predict(train, start, finish, changed[:, start])
                np.testing.assert_array_equal(held_progress, replay_progress)
                for arm in ARMS:
                    np.testing.assert_array_equal(estimates[arm], replay[arm])
            data.update({f"{key}_{name}": values for name, values in {
                "actual": held[:, finish], "source_progress": held_progress, **estimates}.items()})
            tests[key] = {"start_stage": start, "target_stage": finish,
                          "scores": score(held[:, finish], estimates, groups),
                          "test_target_permuted_and_replaced_prediction_invariant": True}
    result = {"panel_sha256": sha256(panel.read_bytes()).hexdigest(),
              "train_rows": np.flatnonzero(training | development).tolist(),
              "test_rows": np.flatnonzero(test).tolist(), "by_group_progress": ranking,
              "progress_macro": {metric: float(np.mean([entry[metric] for entry in ranking.values()]))
                                 for metric in ("cross_stage_concordance", "within_history_concordance",
                                                "normalized_stage_mae")},
              "future_tests": tests}
    return result, data


def verify(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    archive = path.parent / "predictions.npz"
    assert result["prediction_sha256"] == sha256(archive.read_bytes()).hexdigest()
    with np.load(archive, allow_pickle=False) as saved:
        for dataset, record in result["datasets"].items():
            prefix = f"{dataset}_"
            groups = saved[prefix+"group"]
            ranking = rank_scores(saved[prefix+"stage_progress"], groups)
            for group, entry in ranking.items():
                for metric, values in entry.items():
                    np.testing.assert_allclose(values, record["by_group_progress"][group][metric], atol=1e-12, rtol=0)
            for key, test in record["future_tests"].items():
                estimates = {arm: saved[f"{prefix}{key}_{arm}"] for arm in ARMS}
                actual = saved[f"{prefix}{key}_actual"]
                np.testing.assert_array_equal(actual, saved[prefix+"held_state"][:, test["target_stage"]])
                replay = score(actual, estimates, groups)
                for arm, values in replay.items():
                    for group, value in values["by_group"].items():
                        np.testing.assert_allclose(value, test["scores"][arm]["by_group"][group], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(values["macro"], test["scores"][arm]["macro"], atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cuomo", "jerber", "verify"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        print(f"Verified {args.verify}", flush=True)
        return
    if not args.cuomo or not args.jerber:
        parser.error("supply --cuomo and --jerber")
    args.out.mkdir(exist_ok=True, parents=True)
    datasets, arrays = {}, {}
    for name, panel in (("Cuomo", args.cuomo), ("Jerber", args.jerber)):
        datasets[name], stored = evaluate(panel, name)
        arrays.update({f"{name}_{key}": value for key, value in stored.items()})
    archive = args.out / "predictions.npz"
    np.savez_compressed(archive, **arrays)
    receipt = args.out / "scores.json"
    result = {"datasets": datasets, "ridge": RIDGE, "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "prediction_sha256": sha256(archive.read_bytes()).hexdigest()}
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    verify(receipt)
    print(json.dumps({key: {"progress": value["progress_macro"],
                            "future": {pair: {arm: item["macro"] for arm, item in test["scores"].items()}
                                       for pair, test in value["future_tests"].items()}}
                      for key, value in datasets.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
