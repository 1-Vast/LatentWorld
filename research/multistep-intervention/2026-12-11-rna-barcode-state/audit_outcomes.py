"""Check held-label isolation and test the independent gDNA technical file split."""

import argparse
import json
from pathlib import Path

import numpy as np

from barcode_state import ACTIONS, evaluate, inputs
from verify import dd_mse


MODELS = ("gdna", "rna_future", "rna_repeated", "rna_repeated_swap", "rna_full_direct")


def split_scores(result, pooled_path, primary_path):
    with np.load(pooled_path, allow_pickle=False) as pooled, np.load(primary_path, allow_pickle=False) as primary:
        assert np.array_equal(pooled["labels"], primary["labels"])
        index = {name: i for i, name in enumerate(pooled["genes"])}
        primary_reads = np.zeros_like(pooled["reads"])
        primary_reads[:, [index[name] for name in primary["genes"]]] = primary["reads"]
        assert np.all(primary_reads <= pooled["reads"])
        remainder = pooled["reads"] - primary_reads
        ids = {name: j for j, name in enumerate(pooled["labels"])}
    full = []
    checked = 0
    not_comparable = set()
    for p, pre in enumerate(ACTIONS):
        for fold in range(5):
            with np.load(result/f"fold_{p}_{fold}.npz", allow_pickle=False) as f:
                actions = f["actions"]
                cols = [index[c] for c in f["clone"]]
                first = np.zeros_like(f["observed"], dtype=float)
                second = np.zeros_like(first)
                available = []
                for a in actions:
                    row = ids[pre+"to"+ACTIONS[a]]
                    np.testing.assert_array_equal(primary_reads[row, cols]+remainder[row, cols],
                                                  f["observed"][:, a])
                    n0, n1 = primary_reads[row].sum(), remainder[row].sum()
                    if min(n0, n1) <= 0:
                        not_comparable.add(pre+"to"+ACTIONS[a])
                        continue
                    first[:, a] = primary_reads[row, cols]*(min(n0, n1)/n0)
                    second[:, a] = remainder[row, cols]*(min(n0, n1)/n1)
                    available.append(a)
                    checked += len(cols)
                if len(available) < 2:
                    continue
                stats = {part: {name: dd_mse(f[f"forecast_{name}"], y, available, 0.5) for name in MODELS}
                         for part, y in (("primary_file", first), ("disjoint_remainder", second),
                                         ("pooled_with_same_coverage", f["observed"]))}
                full.append((pre, stats))
    assert checked > 0
    summary = {}
    for name in (*ACTIONS, "all"):
        use = [r for p, r in full if name in (p, "all")]
        summary[name] = {part: {model: float(np.sqrt(np.mean([d[part][model] for d in use])))
                                for model in MODELS} for part in use[0]}
    return {"tested_count_pairs": checked, "no_second_technical_file": sorted(not_comparable), "rmse": summary}


def held_mutation(rna, gdna, result, mutated):
    data = inputs(rna, gdna)
    hold = data["prefixes"] == 2
    table = data["targets"]
    perturb = np.arange(len(table))+11
    table[hold, 0] = 500*perturb[hold]
    table[hold, 1] = 100*np.flip(perturb[hold])
    evaluate(data, mutated)
    checked = 0
    for k in range(5):
        filename = f"fold_2_{k}.npz"
        with np.load(result/filename, allow_pickle=False) as original, np.load(mutated/filename, allow_pickle=False) as changed:
            assert not np.array_equal(original["observed"], changed["observed"])
            assert original.files == changed.files
            for key in original.files:
                if key != "observed":
                    np.testing.assert_array_equal(original[key], changed[key])
                    checked += 1
    return {"held_prefix": "DabTram", "held_clone_folds": 5, "unchanged_arrays": checked}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cut", "pooled", "primary", "results", "mutated", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summary = {"disjoint_technical_files": split_scores(args.results, args.pooled, args.primary),
               "outer_holdout_mutation": held_mutation(args.cut, args.pooled, args.results, args.mutated)}
    args.output.write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
