"""Fit held-suffix RNA contrasts on the author-supplied expression matrix."""

import argparse
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path

import numpy as np


BLOCKS = ("AICAR", "PMA", "compound C", "dexamethasone")
SUFFIXES = ("DMSO", "trametinib", "tram+JNKIN8", "tram+T5224")
QC = {"Sample_141", "Sample_147"}
FISH = {"FKBP5", "TGM2", "LTBP1"}


def load(matrix, design):
    with design.open(newline="", encoding="utf-8-sig") as stream:
        samples = {row["samples"]: row for row in csv.DictReader(stream, delimiter="\t")}
    keys = [key for key, row in samples.items() if key not in QC and row["treatment"] in SUFFIXES]
    indices = {key: index for index, key in enumerate(keys)}
    identity = [(BLOCKS.index(samples[key]["group"]), SUFFIXES.index(samples[key]["treatment"]),
                 ("no", "yes").index(samples[key]["pretreat"])) for key in keys]
    if len(samples) != 192 or len(keys) != 94:
        raise ValueError("Unexpected common-suffix sample count or study size")
    genes = {}
    with gzip.open(matrix, mode="rt", newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream, delimiter="\t")
        header = next(rows)
        if header[:8] != ["geneID", "samples", "expression", "condition", "group",
                           "pretreat", "indexjumped", "treatment"]:
            raise ValueError("Unexpected GEO expression header")
        for gene, key, value, _, block, history, _, suffix, *_ in rows:
            index = indices.get(key)
            if index is None:
                continue
            sample = samples[key]
            if (block, history, suffix) != (sample["group"], sample["pretreat"], sample["treatment"]):
                raise ValueError(f"GEO and author conditions disagree for {key}")
            if gene not in genes:
                genes[gene] = [None] * len(keys)
            if genes[gene][index] is not None:
                raise ValueError(f"Repeated expression for {gene}, {key}")
            genes[gene][index] = float(value) if value != "NA" else np.nan
    if not genes or any(None in row for row in genes.values()):
        raise ValueError("Incomplete common-suffix expression")
    return np.array(list(genes)), np.array(list(genes.values())).T, np.array(identity)


def design_matrix(b, a):
    return np.column_stack((np.ones(len(b)), np.eye(4)[b], np.eye(4)[a]))


def factorize(z, observed, positive):
    # Two starts for both candidates. Select exclusively on observed entries.
    best = None
    for initial in (np.ones(4), np.array([0.5, -1.5, 1.5, -0.5])):
        scale = (np.abs(initial) if positive else initial)[:, None] * np.ones((1, z.shape[-1]))
        for _ in range(80):
            state = np.einsum("ba,bak,ak->bk", observed, z, scale) / (
                observed @ (scale ** 2) + 0.01
            )
            scale = np.einsum("ba,bak,bk->ak", observed, z, state) / (
                observed.T @ (state ** 2) + 0.01
            )
            if positive:
                scale = np.maximum(scale, 1e-3)
        fitted = state[:, None, :] * scale[None, :, :]
        loss = np.sum(((fitted - z) * observed[:, :, None]) ** 2)
        loss += 0.01 * (np.sum(state ** 2) + np.sum(scale ** 2))
        if best is None or loss < best[0]:
            best = loss, state, scale
    _, state, scale = best
    normalization = np.max(np.abs(scale), axis=0)
    normalization[normalization == 0] = 1
    return state * normalization, scale / normalization


def metrics(actual, predicted):
    residual = predicted - actual
    return {
        "contrast_mse": float(np.mean(residual ** 2)),
        "double_difference_mse": float(np.mean((residual[1] - residual[0]) ** 2)),
    }


def evaluate(genes, values, identity, output):
    output.mkdir(parents=True, exist_ok=True)
    cells = {(b, a, h): np.all(identity == [b, a, h], axis=1)
             for b, a, h in np.ndindex(4, 4, 2)}
    if any(int(rows.sum()) not in (2, 3) for rows in cells.values()):
        raise ValueError("Incomplete RNA rectangle")
    folded = []
    for block in range(4):
        for first, second in combinations(range(4), 2):
            pair = [first, second]
            observed = np.ones((4, 4), dtype=bool)
            observed[block, pair] = False
            train = values[observed[identity[:, 0], identity[:, 1]]]
            finite = np.all(np.isfinite(train), axis=0)
            expressed = finite & (np.mean(train, axis=0) >= 1) & ~np.isin(genes, list(FISH))
            selected = values[:, expressed]
            if not np.all(np.isfinite(selected)):
                raise ValueError("Unscorable held expression after train-only filtering")
            contrast = np.empty((4, 4, np.count_nonzero(expressed)))
            for b, a in np.ndindex(4, 4):
                contrast[b, a] = selected[cells[b, a, 1]].mean(0) - selected[cells[b, a, 0]].mean(0)
            _, s, axes = np.linalg.svd(contrast[observed], full_matrices=False)
            axes = axes[:3]
            typical = np.sqrt(np.mean(s[:3] ** 2) / np.count_nonzero(observed))
            z = np.zeros((4, 4, 3))
            z[observed] = (contrast[observed] @ axes.T) / typical
            b, a = np.where(observed)
            x = design_matrix(b, a)
            coef = np.linalg.solve(x.T @ x + np.diag([0] + [0.01] * 8), x.T @ contrast[observed])
            actual = contrast[block, pair]
            predictions = {
                "zero": np.zeros_like(actual),
                "block_mean": np.repeat(contrast[block, observed[block]].mean(0)[None], 2, axis=0),
                "additive_direct": design_matrix([block, block], pair) @ coef,
            }
            state, flow_scale = factorize(z, observed, positive=True)
            direct_state, direct_scale = factorize(z, observed, positive=False)
            predictions["positive_flow"] = (state[block] * flow_scale[pair]) @ axes * typical
            predictions["signed_direct"] = (direct_state[block] * direct_scale[pair]) @ axes * typical
            swaps = np.stack([(state[i] * flow_scale[pair]) @ axes * typical
                              for i in range(4) if i != block])
            result = {name: metrics(actual, pred) for name, pred in predictions.items()}
            swap_scores = [metrics(actual, prediction) for prediction in swaps]
            result["swap"] = {key: float(np.mean([r[key] for r in swap_scores])) for key in swap_scores[0]}
            np.savez_compressed(output / f"fold_{block}_{first}_{second}.npz", genes=genes[expressed],
                                actual=actual, axes=axes, state=state, scale=flow_scale,
                                typical=typical, swapped=swaps, **predictions)
            folded.append({"block": BLOCKS[block], "suffixes": [SUFFIXES[i] for i in pair],
                           "genes": int(len(axes[0])), "metrics": result})
    groups = {name: [row for row in folded if row["block"] == name] for name in BLOCKS}
    groups["all"] = folded
    summary = {group: {method: {metric.replace("_mse", "_rmse"): float(np.sqrt(np.mean([
        row["metrics"][method][metric] for row in rows
    ]))) for metric in folded[0]["metrics"][method]} for method in folded[0]["metrics"]}
               for group, rows in groups.items()}
    counts = {BLOCKS[b] + " | " + SUFFIXES[a] + " | " + ("no", "yes")[h]: int(rows.sum())
              for (b, a, h), rows in cells.items()}
    result = {"aggregate": summary, "sample_counts": counts, "folds": folded}
    (output / "scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("design", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(*load(args.matrix, args.design), args.output)
