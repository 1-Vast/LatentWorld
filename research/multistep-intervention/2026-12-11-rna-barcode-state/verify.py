"""Replay the saved state and test late-read count sensitivity on the held cohorts."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.io import mmread

from barcode_state import ACTIONS, advance, score


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def validate_counts(cut, archived):
    genes = (cut/"genes.txt").read_text(encoding="utf-8").splitlines()
    old_genes = (archived/"genes.tsv").read_text(encoding="utf-8").splitlines()
    if old_genes[0] == "gene":
        old_genes = old_genes[1:]
    assert genes == old_genes
    new = table(cut/"groups.tsv")
    old = table(archived/"split_000.tsv")
    old_pos = {(r["library"], r["clone"]): i for i, r in enumerate(old)}
    data = np.memmap(cut/"umi.i32", mode="r", dtype="<i4", shape=(len(new), 2, len(genes)))
    with gzip.open(archived/"split_000.mtx.gz", "rb") as f:
        matrix = mmread(f).tocsr()
    n = len(old)
    assert matrix.shape == (2*n, len(genes))
    checked = 0
    for j, record in enumerate(new):
        key = (record["prefix"], record["clone"])
        if key not in old_pos:
            continue
        idx = old_pos[key]
        assert int(old[idx]["n_A"]) + int(old[idx]["n_B"]) == int(record["left"]) + int(record["right"])
        np.testing.assert_array_equal(data[j].sum(0), (matrix[idx] + matrix[idx+n]).toarray().ravel())
        checked += 1
    assert checked > 0
    return {"shared_cut_groups": checked, "verified_group_gene_sums": checked*len(genes)}


def dd_mse(pred, counts, actions, pseudocount):
    obs = np.log(counts[:, actions]+pseudocount)
    contrast_error = pred[:, actions] - obs
    diff = contrast_error[:, :, None] - contrast_error[:, None, :]
    ids = np.triu_indices(len(actions), 1)
    pairs = diff[:, ids[0], ids[1]]
    pairs -= pairs.mean(0)
    return float(2*len(pairs)/(len(pairs)-1)*np.mean(pairs**2))


def replay(path, cut, archived):
    frozen = json.loads((path/"scores.json").read_text(encoding="utf-8"))
    discrepancies = []
    repeats = []
    outcomes = 0
    replayed_paths = 0
    for record in frozen["folds"]:
        folder = f"fold_{ACTIONS.index(record['prefix'])}_{record['fold']}.npz"
        with np.load(path/folder, allow_pickle=False) as f:
            log_cut = f["log_cut"][:, None]
            observed = f["observed"]
            actions = f["actions"]
            outcomes += observed[:, actions].size
            predictions = {name: f[f"forecast_{name}"] for name in record["metrics"]}
            for name, prediction in predictions.items():
                if name.startswith("rna_") or name == "gdna":
                    kind = name.removesuffix("_swap")
                    state = f[f"state_{kind}"]
                    rates = f[f"parameters_{kind}"]
                    if name.endswith("_swap"):
                        state = np.column_stack([state[:, :5], state[f["swap"], 5:]])
                    twice = advance(advance(log_cut, state, rates, 14), state, rates, 14)
                    discrepancies.append(float(np.max(abs(twice-prediction))))
                    replayed_paths += observed[:, actions].size
                else:
                    k = "log_start" if name == "pretreatment_carry" else "log_cut"
                    np.testing.assert_allclose(prediction, np.repeat(f[k][:, None], 3, axis=1))
                for key, value in score(prediction, observed, actions).items():
                    np.testing.assert_allclose(value, record["metrics"][name][key], atol=1e-12)
            details = {"prefix": record["prefix"], "fold": record["fold"], "clone": f["clone"],
                       "predictions": predictions, "observed": observed, "actions": actions}
            repeats.append(details)
    assert max(discrepancies) < 1e-10
    models = ("gdna", "rna_future", "rna_repeated", "rna_repeated_swap", "rna_full_direct")
    sensitivity = {}
    for group in (*ACTIONS, "all"):
        eligible = [r for r in repeats if group in ("all", r["prefix"])]
        sensitivity[group] = {str(pc): {model: float(np.sqrt(np.mean([
            dd_mse(r["predictions"][model], r["observed"], r["actions"], pc) for r in eligible
        ]))) for model in models} for pc in (0.5, 1.0, 5.0, 10.0)}
    dabs = [r for r in repeats if r["prefix"] == "DabTram"]
    gains = {model: [] for model in models if model != "gdna"}
    for clone in {c for row in dabs for c in row["clone"]}:
        for model in gains:
            mse = []
            for row in dabs:
                keep = row["clone"] != clone
                a = row["actions"]
                y = row["observed"][keep]
                mse.append([dd_mse(row["predictions"][m][keep], y, a, 0.5) for m in ("gdna", model)])
            a, b = np.sqrt(np.mean(mse, axis=0))
            gains[model].append(float(a-b))
    return {"raw_cut_reconciliation": validate_counts(cut, archived), "held_endpoints": outcomes,
            "saved_state_replay_paths": replayed_paths, "max_replay_error": max(discrepancies),
            "pseudocount_dd_rmse": sensitivity,
            "post_readout_dabtram_delete_one_test_clone_gain": {k: [min(v), max(v)] for k, v in gains.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("result", "cut", "archived", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(replay(args.result, args.cut, args.archived), indent=2)+"\n", encoding="utf-8")
