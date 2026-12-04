"""Rebuild GSE100521 test targets from GEO intensities and score saved predictions.

Independent of the fitting and summarization modules. Run on the experiment host:
    python operator_check.py EXPERIMENT_DIR PATH_TO_GEO_GZIP
"""
import argparse
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np


def original_measurements(path):
    with gzip.open(path, "rt", encoding="utf-8-sig") as stream:
        header = stream.readline().rstrip().split("\t")
        columns = []
        labels = []
        for col in range(1, len(header), 2):
            # The GEO table alternates intensity and detection-P columns.
            name = header[col]
            m = re.fullmatch(r"(nonCF_Subject|CF_Patient)\s+(\d+)_(.+)", name, re.I)
            if m:
                labels.append(("H" if m[1].lower().startswith("non") else "C", m[2], m[3].strip()))
                columns.append(col)
        if len(set(labels)) != 72 or len(columns) != 72:
            raise ValueError("Expected precisely 72 unique fluorescence columns")
        matrix = np.loadtxt(stream, delimiter="\t", usecols=columns, ndmin=2)
    expr = np.log2(np.maximum(matrix, 1))
    expr -= np.median(expr, axis=0, keepdims=True)
    return {(prefix + donor, arm): expr[:, i].astype(np.float32)
            for i, (prefix, donor, arm) in enumerate(labels)}


def errors(pred, target, names, actions):
    delta = pred.astype(float) - target
    absolute = np.sqrt(np.mean(delta ** 2, axis=-1)).mean()
    branch = []
    interaction = []
    for ai, aj in combinations(range(len(actions)), 2):
        # Derive both effects independently on original coordinates.
        observed = target[:, ai].astype(float) - target[:, aj]
        estimated = pred[:, ai].astype(float) - pred[:, aj]
        branch.append(np.sqrt(np.mean((estimated - observed) ** 2, axis=-1)).mean())
        cohort = []
        for group in sorted(set(n[0] for n in names)):
            ids = [i for i, n in enumerate(names) if n[0] == group]
            if len(ids) != 2:
                raise ValueError("Expected two unseen donors in each original cohort")
            i, j = ids
            err = (estimated[i] - estimated[j]) - (observed[i] - observed[j])
            cohort.append(np.sqrt(np.mean(err * err)))
        interaction.append(cohort)
    return absolute, float(np.mean(branch)), np.mean(interaction, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("geo", type=Path)
    args = parser.parse_args()
    exp = args.experiment_dir
    original = original_measurements(args.geo)
    run = json.loads((exp / "run.json").read_text())
    actions = run["actions"]
    max_diff = dict(target=0., source=0., common=0., swap=0.)
    curve = {}
    inspected = 0
    donor_pairs = []
    with np.load(exp / "predictions.npz") as z:
        donors = z["names"].astype(str)
        budget_keys = sorted(key[:-6] for key in z if key.endswith("_truth"))
        for key in budget_keys:
            panel = z[key + "_panel"]
            train = z[key + "_train"]
            test = z[key + "_test"]
            train_names = donors[train]
            test_names = donors[test]
            if set(train_names) & set(test_names):
                raise ValueError("A test donor occurs in training")
            fixed_panel = np.argsort(-(original[train_names[0], "No Tx"] +
                                       original[train_names[1], "No Tx"]) / 2, kind="stable")[:64]
            np.testing.assert_array_equal(fixed_panel, panel)
            def samples(names, treatments):
                return np.stack([[original[n, a][panel] for a in treatments] for n in names])
            target = samples(test_names, actions)
            source = samples(test_names, ["No Tx"])[:, 0]
            train_effect = (samples(train_names, actions).astype(float) -
                            samples(train_names, ["No Tx"]))
            mask = z[key + "_mask"]
            mean = np.stack([train_effect[mask[:, i], i].mean(0) for i in range(len(actions))])
            max_diff["source"] = max(max_diff["source"], float(np.max(abs(source-z[key+"_source"]))))
            max_diff["target"] = max(max_diff["target"], float(np.max(abs(target-z[key+"_truth"]))))
            other = [next(j for j,n in enumerate(test_names) if n!=who and n[0]==who[0])
                     for who in test_names]
            if key.endswith("_n8_a4"):
                donor_pairs.extend([sorted([test_names[i],test_names[j]]) for i,j in enumerate(other) if i<j])
            budget = key.split("_", 1)[1]
            for kind in run["method"]:
                for seed in run["seeds"]:
                    pred = z[f"{key}_{kind}_{seed}"]
                    wrong = z[f"{key}_{kind}_{seed}_swap"]
                    baseline = source[:,None].astype(float)
                    expected_swap = baseline + (pred.astype(float)-baseline)[other]
                    max_diff["swap"] = max(max_diff["swap"], float(np.max(abs(wrong-expected_swap))))
                    if kind == "common":
                        max_diff["common"] = max(max_diff["common"], float(np.max(abs(pred-baseline-mean))))
                    if not np.isfinite(pred).all():
                        raise ValueError(f"Non-finite prediction {key}/{kind}/{seed}")
                    a,b,interaction = errors(pred, target, test_names, actions)
                    metrics = curve.setdefault(budget, {}).setdefault(kind, [])
                    metrics.append([a,b,*interaction])
                    inspected += 1
    if max(max_diff.values())>2e-6:
        raise ValueError(f"Original reconstruction mismatch: {max_diff}")
    # Identical group counts per fold. Collapse two seeds per fold, never treating
    # their repeated outcomes (or six contrasts per person) as new biological units.
    summary = {}
    for budget, by_model in curve.items():
        summary[budget] = {}
        for kind, rows in by_model.items():
            folded = np.array(rows).reshape(-1, len(run["seeds"]), 4).mean(axis=1)
            summary[budget][kind] = dict(endpoint=float(folded[:,0].mean()),
                                         branch=float(folded[:,1].mean()),
                                         did=float(folded[:,2:].mean()),
                                         did_by_pair=folded[:,2:].ravel().tolist())
    report = dict(records=inspected, original_sha256=hashlib.sha256(args.geo.read_bytes()).hexdigest(),
                  raw_max_abs=max_diff, donor_pairs=donor_pairs, by_budget=summary)
    (exp / "independent-operator.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"records": inspected, "raw_max_abs": max_diff,
                      "full_did": {k:v["did"] for k,v in summary["n8_a4"].items()}}))


if __name__ == "__main__":
    main()
