"""Ablate restoration of training path mean displacement outside the PCA basis."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from gse306207 import CONDITIONS, score
from run import edges, grouped_scores, phase_condition, rollout, split_panel
from successor import PCASuccessor, condition_design


ARMS = ("pca", "pca_with_complement")
PARAMETERS = {"rank": 16, "ridge": 1., "shrink": .5}
DATASETS = ("cuomo", "jerber", "gse306207")


def fit(source, target, conditions):
    source_rank = int(np.linalg.matrix_rank(source - source.mean(0)))
    model = PCASuccessor.fit(source, target, conditions,
                            **{**PARAMETERS, "rank": min(PARAMETERS["rank"], source_rank)})
    design = condition_design(len(source), conditions)
    offset = np.linalg.pinv(design) @ (target - source)
    complement = offset - (offset @ model.basis) @ model.basis.T
    np.testing.assert_allclose(complement @ model.basis, 0., atol=1e-12)
    return model, complement


def step(model, complement, current, condition):
    return model.step(current, condition) + condition_design(len(current), condition) @ complement


def standard(name, panel):
    history, unit, genes, _, fit_rows, development, test = split_panel(panel, name.title())
    train, held = history[fit_rows | development], history[test]
    stages = held.shape[1] - 1
    model, complement = fit(*edges(train))

    def forecast(offset):
        def successor(current, phase):
            return step(model, offset, current, phase_condition(len(current), stages, phase))

        return rollout(successor, held[:, 0], stages)

    predictions = dict(zip(ARMS, (forecast(np.zeros_like(complement)), forecast(complement)), strict=True))
    expected = condition_design(stages, np.eye(stages)) @ complement
    error = predictions[ARMS[1]] - predictions[ARMS[0]]
    np.testing.assert_allclose(error, np.broadcast_to(expected.cumsum(0), error.shape), atol=1e-12)
    scores = {arm: grouped_scores(pred, held[:, 1:], unit[test]) for arm, pred in predictions.items()}
    detail = {"pca_dimensions": model.basis.shape[1], "scores": scores,
              "macro_rmse": {arm: np.mean(list(groups.values()), axis=0).tolist() for arm, groups in scores.items()}}
    return detail, {"initial": held[:, 0], "target": held[:, 1:], "gene": genes, "group": unit[test],
                    "row": np.flatnonzero(test), **predictions}


def gse(panel):
    with np.load(panel, allow_pickle=False) as archive:
        tpm, gene = archive["tpm"], archive["gene"]
    records, arrays = {}, {}
    for a, b in ((0, 1), (1, 0)):
        keep = tpm[a].max(0) >= 1.
        train, held = np.log1p(tpm[a][:, keep]), np.log1p(tpm[b][:, keep])
        model, complement = fit(train[[0, 1, 1]], train[1:], CONDITIONS)
        predictions = {}
        for arm, offset in zip(ARMS, (np.zeros_like(complement), complement), strict=True):
            first = step(model, offset, held[:1], CONDITIONS[:1])
            last = step(model, offset, np.repeat(first, 2, axis=0), CONDITIONS[1:])
            predictions[arm] = np.concatenate((first, last))
        np.testing.assert_allclose(predictions[ARMS[1]], held[0] + train[1:] - train[0], atol=1e-12)
        key = f"{a+1}_to_{b+1}"
        records[key] = {"pca_dimensions": model.basis.shape[1], "genes": int(keep.sum()),
                        "scores": score(held[1:], predictions)}
        arrays.update({f"{key}_{field}": value for field, value in
                       {"initial": held[0], "target": held[1:], "gene": gene[keep], **predictions}.items()})
    macro = {arm: {path: float(np.mean([row["scores"][arm][path] for row in records.values()]))
                   for path in next(iter(records.values()))["scores"][arm]} for arm in ARMS}
    return {"folds": records, "macro_rmse": macro}, arrays


def verify(path):
    receipt = json.loads(path.read_text(encoding="utf-8"))
    archive = path.parent / receipt["prediction_file"]
    assert receipt["prediction_sha256"] == digest(archive)
    with np.load(archive, allow_pickle=False) as data:
        for name in DATASETS[:2]:
            prefix = f"{name}_"
            for arm in ARMS:
                actual = grouped_scores(data[prefix+arm], data[prefix+"target"], data[prefix+"group"])
                expected = receipt["datasets"][name]["scores"][arm]
                assert actual.keys() == expected.keys()
                for group in actual:
                    np.testing.assert_allclose(actual[group], expected[group], atol=1e-14, rtol=0)
                np.testing.assert_allclose(np.mean(list(actual.values()), axis=0),
                                           receipt["datasets"][name]["macro_rmse"][arm], atol=1e-14, rtol=0)
        study = receipt["datasets"]["gse306207"]
        for key, record in study["folds"].items():
            prefix = f"gse306207_{key}_"
            calculated = score(data[prefix+"target"], {arm: data[prefix+arm] for arm in ARMS})
            for arm in ARMS:
                np.testing.assert_allclose(list(calculated[arm].values()), list(record["scores"][arm].values()),
                                           atol=1e-14, rtol=0)
        for arm in ARMS:
            macro = np.mean([list(record["scores"][arm].values()) for record in study["folds"].values()], axis=0)
            np.testing.assert_allclose(macro, list(study["macro_rmse"][arm].values()), atol=1e-14, rtol=0)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in DATASETS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        print(f"Verified {args.verify}")
        return
    panels = {name: getattr(args, name) for name in DATASETS}
    if not args.out or not all(panels.values()):
        parser.error("supply --cuomo, --jerber, --gse306207 and --out")
    args.out.mkdir(parents=True, exist_ok=True)
    records, arrays = {}, {}
    for name, panel in panels.items():
        records[name], fields = gse(panel) if name == "gse306207" else standard(name, panel)
        arrays.update({f"{name}_{field}": value for field, value in fields.items()})
    archive = args.out / "pca_complement_predictions.npz"
    np.savez_compressed(archive, **arrays)
    receipt = args.out / "pca_complement_scores.json"
    result = {
        "parameters": PARAMETERS, "datasets": records,
        "panel_sha256": {name: digest(panel) for name, panel in panels.items()},
        "code_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                        ("pca_complement.py", "successor.py", "run.py", "gse306207.py")},
        "prediction_file": archive.name, "prediction_sha256": digest(archive),
    }
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    verify(receipt)
    print(json.dumps({key: item["macro_rmse"] for key, item in records.items()}, indent=2))


if __name__ == "__main__":
    main()
