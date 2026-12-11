"""Do nearby held clonal cut states really have similar distributions after BOTH suffixes?"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_halves import assign, load_cells


def weighted_quantiles(x, w):
    pos = np.argsort(x, kind="stable")
    cumulative = w[pos].cumsum()
    return x[pos[np.searchsorted(cumulative, np.array([.25, .5, .75]) * cumulative[-1])]]


def train_readouts(expr, group, train):
    selected = np.isin(group, train)
    x = expr[selected]
    counts = np.bincount(group[selected])
    weights = 1. / (len(train) * counts[group[selected]])
    center = weights @ x
    _, vectors = np.linalg.eigh((x - center).T @ (weights[:, None] * (x - center)))
    axes = vectors[:, -2:].T.copy()
    axes *= np.sign(axes[np.arange(2), abs(axes).argmax(1)])[:, None]
    projected = (expr - center) @ axes.T
    thresholds = np.stack([weighted_quantiles(projected[selected, j], weights) for j in range(2)])
    features = (projected[:, :, None] <= thresholds[None, :, :]).reshape(len(group), 6)
    return features, axes, thresholds, center


def grouped_half(features, groups, side, n_groups):
    index = groups + side.astype(int) * n_groups
    totals = np.bincount(index, minlength=2 * n_groups)
    out = np.zeros((len(totals), features.shape[1]))
    np.add.at(out, index, features)
    return np.divide(out, totals[:, None], out=np.full_like(out, np.nan),
                     where=totals[:, None] > 0).reshape(2, n_groups, features.shape[1])


def main(args):
    units = pd.read_csv(args.cells / "groups.tsv", sep="\t")
    cells = pd.read_csv(args.cells / "cells.tsv", sep="\t")
    genes = (args.cells / "genes.txt").read_text().splitlines()
    sparse = load_cells(args.cells, len(cells), len(genes))
    totals = np.asarray(sparse.sum(1)).ravel()
    assert (totals > 0).all()
    idx = {(r.library, r.clone): i for i, r in units.iterrows()}
    group = np.array([idx[k] for k in zip(cells.library, cells.clone)])
    members = [np.flatnonzero(group == j) for j in range(len(units))]
    ids = cells.cell_id.tolist()
    partitions = [assign(members, ids, k) for k in range(5)]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in range(5):
        with np.load(args.strict / "seen" / f"fold_{fold}.npz") as fit:
            train, held = fit["train_source"], fit["test_source"]
            cols = fit["panel_index"][16:]
            np.testing.assert_array_equal(fit["targets"], np.array(genes)[cols])
            expr = np.log1p(1e4 * sparse[:, cols].toarray() / totals[:, None])
            features, axes, thresholds, center = train_readouts(expr, group, train)
            halves = [grouped_half(features, group, side, len(units)) for side in partitions]
            pos = {v: i for i, v in enumerate(held)}
            arrays = {"axes": axes, "thresholds": thresholds, "cell_mean": center,
                      "target_genes": fit["targets"], "train_groups": train}
            for key in (k for k in fit.files if "__" in k and k.endswith("_test")):
                pair = key[:-5]
                triplets = fit[key]
                for j, k in itertools.combinations(range(len(triplets)), 2):
                    x, a, b = triplets[j]
                    y, u, v = triplets[k]
                    assert units.library[x] == units.library[y] and units.clone[x] != units.clone[y]
                    ix, iy = pos[x], pos[y]
                    for seed, half in enumerate(halves):
                        delta = half[:, [a, b]] - half[:, [u, v]]
                        across = (delta[0] * delta[1]).mean(1)
                        interaction = (delta[:, 0] - delta[:, 1]).prod(0).mean()
                        assert np.isfinite(across).all() and np.isfinite(interaction)
                        for state in ("plain_A", "plain_AB", "branch_A", "branch_AB"):
                            cut = fit[state + "_cut"]
                            distance = np.sum((cut[ix] - cut[iy]) ** 2)
                            rows.append((fold, pair, units.library[x], units.clone[x], units.clone[y],
                                         seed, state, distance, across[0], across[1], interaction))
            np.savez_compressed(out / f"readout_{fold}.npz", **arrays)
    cols = ["fold","pair","first","c","d","seed","state","distance","first_arm","second_arm","interaction"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(out / "all_pairs.csv", index=False)
    blocks = []
    groups = ["fold", "pair", "first", "seed", "state"]
    for key, g in df.groupby(groups):
        n = len(g) // 2
        if not n or g.distance.max() == g.distance.min():
            continue
        order = g.sort_values(["distance","c","d"])
        near, far = order.iloc[:n], order.iloc[-n:]
        def mean_cost(t):
            return float((t.first_arm.mean() + t.second_arm.mean()) / 2)
        blocks.append((*key, len(g), n, mean_cost(near), mean_cost(far),
                       near.interaction.mean(), far.interaction.mean()))
    b = pd.DataFrame(blocks, columns=groups+["total_pairs","selected","near","far","near_int","far_int"])
    b.to_csv(out / "blocks.csv", index=False)
    stats = {}
    for (state, seed), part in b.groupby(["state", "seed"]):
        # Average folds of a biological path pair, then average named path pairs.
        path = part.groupby("pair")[["near","far","near_int","far_int"]].mean()
        means = path.mean()
        stats.setdefault(state, {})[str(seed)] = dict(means.to_dict(), fold_path_blocks=len(part),
            path_pairs=len(path), selected_each_side=int(part.selected.sum()),
            far_above_near=int((path.far > path.near).sum()),
            per_path=path.to_dict(orient="index"))
    summary = dict(functionals="Two training-cut RNA PCs, 3 training-cut single-cell CDF thresholds each.",
        eligible_pair_instances=int(len(df[(df.seed==0) & (df.state=="branch_AB")])),
        interpretation="Signed cross-half inner product. Both required endpoints, equal action weights. No tolerance margin or independent culture replication.",
        stats=stats)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cells", "strict", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    main(parser.parse_args())
