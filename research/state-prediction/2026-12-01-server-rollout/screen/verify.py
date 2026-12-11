"""Reconstruct the two screening tasks from server line scores using NumPy only."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SERVER = HERE / "server"


def select(scores, budget, tolerance=1e-10):
    cut = sorted(scores, reverse=True)[budget - 1]
    chosen = (scores > cut + tolerance).astype(float)
    tie = abs(scores - cut) <= tolerance
    chosen[tie] = (budget - chosen.sum()) / tie.sum()
    return chosen


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def verify_cell_line_ranking():
    report = json.loads((SERVER / "results.json").read_text())
    data = np.load(SERVER / "predictions.npz")
    pack = HERE.parent / "evidence/mixseq-expt10.npz"
    assert report["data_sha256"] == sha256(pack.read_bytes()).hexdigest()
    with np.load(pack) as source:
        truth = dict(zip(zip(source["drug"], source["cell"]), source["activity"]))
    check(data["truth"], [truth[key] for key in zip(data["drug"], data["cell"])])
    for arm, stored in report["summary"]["within_drug"].items():
        scores = []
        for drug in set(data["drug"]):
            rows = data["drug"] == drug
            labels = data["truth"][rows]
            hits = select(labels, int(np.ceil(len(labels) * .2)), 0)
            first = select(data[arm][rows], 1)
            first_three = select(data[arm][rows], 3)
            scores.append([first @ hits, first_three @ hits / 3, labels.max() - first @ labels])
        check(np.mean(scores, axis=0), [stored[k] for k in ("top1", "hit3", "regret")])


def verify_drug_ranking():
    report = json.loads((SERVER / "functional-results.json").read_text())
    extra = json.loads((SERVER / "interaction.json").read_text())
    restored = json.loads((SERVER / "complement-results.json").read_text())
    data = np.load(SERVER / "functional-predictions.npz")
    interaction = np.load(SERVER / "interaction.npz")
    complement = np.load(SERVER / "complement-predictions.npz")
    arms = list(report["summary"]["all"])
    fields = ("hit1", "hit2", "random1", "random2", "oracle1", "oracle2")
    pool = {s: {a: [] for a in arms + ["complement"]} for s in ("all", "discriminating")}
    groups = {s: 0 for s in pool}
    varied = {a: [] for a in arms + ["complement", "interaction"]}
    pack = HERE / "functional.npz"
    assert sha256(pack.read_bytes()).hexdigest() == report["data_sha256"]
    with np.load(pack) as source:
        reference = dict(zip(zip(source["drug"], source["cell"]), source["log2fc"]))
        assert len(reference) == len(source["drug"]) == report["n_records"]
        conditions = list(combinations(sorted(set(source["drug"])), 3))
    for key in ("log2fc", "fold", "drug", "cell"):
        np.testing.assert_array_equal(data[key], interaction[key])
        np.testing.assert_array_equal(data[key], complement[key])
    check(complement["original"], data["successor"])
    for fold, held in enumerate(conditions):
        ft = np.flatnonzero(data["fold"] == fold)
        ids = {(data["drug"][r], data["cell"][r]): r for r in ft}
        assert len(ft) == len(ids) and set(ids) == {key for key in reference if key[0] in held}
        check([data["log2fc"][r] for r in ft], [reference[(data["drug"][r], data["cell"][r])] for r in ft])
        record = report["folds"][fold]
        assert record["held"] == list(held) and record["train"] == len(reference) - len(ft)
        complete = sorted(set.intersection(*[{c for d, c in ids if d == name} for name in held]))
        idx = np.array([[ids[(d, c)] for d in held] for c in complete])
        truth = data["log2fc"][idx] <= -1
        n_hits = truth.sum(1)
        mixed = (n_hits > 0) & (n_hits < 3)
        assert record["candidate_groups"] == len(complete)
        groups["all"] += len(complete)
        groups["discriminating"] += int(mixed.sum())
        for arm in varied:
            saved_scores = {"interaction": (interaction, "score"), "complement": (complement, "complement")}
            archive, key = saved_scores.get(arm, (data, arm))
            scores = archive[key][idx]
            selections = [np.stack([select(row, k) for row in scores]) for k in (1, 2)]
            first, second = [(choice * truth).sum(1) for choice in selections]
            varied[arm].append(int(np.unique(selections[0], axis=0).shape[0]))
            if arm == "interaction":
                saved = extra["folds"][fold]
                check([first.mean(), second.mean()], [saved["hit1"], saved["hit2"]])
                for k, w in enumerate(selections, 1):
                    # Each candidate score vector is matched to every tested cell.
                    check(np.mean(w @ truth.T), saved[f"rematched{k}"])
                continue
            matrix = np.column_stack((first, second, n_hits / 3, 2 * n_hits / 3,
                                      np.minimum(1, n_hits), np.minimum(2, n_hits)))
            pool["all"][arm].append(matrix.mean(0))
            if mixed.any():
                pool["discriminating"][arm].append(matrix[mixed].mean(0))
    for subset in pool:
        for arm in arms:
            stored = report["summary"][subset][arm]
            assert stored["groups"] == groups[subset]
            check(np.mean(pool[subset][arm], axis=0), [stored[k] for k in fields])
        check(np.mean(pool[subset]["complement"], axis=0)[:4],
              [restored["summary"][subset]["complement"][k] for k in fields[:4]])
    return dict(study="absolute HTS ranking", unique_pairs=len(reference), held_triples=len(conditions),
                evaluation_groups=groups, folds_with_different_top1={a: sum(n > 1 for n in ns) for a, ns in varied.items()})


if __name__ == "__main__":
    verify_cell_line_ranking()
    receipt = verify_drug_ranking()
    print(json.dumps(receipt, indent=2))
