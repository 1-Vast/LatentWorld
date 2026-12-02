"""Recover measured clone members on the already locked gene panel."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.io import mmread


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.archive))
    import larry_panel

    with np.load(args.panel) as f:
        ids, counts, x, genes, arms = [f[k] for k in ("clone", "count", "x", "gene_idx", "arms")]
    origin, middle, final = counts[:, 0] > 0, counts[:, 1:3].min(1) > 0, counts[:, 3:5].min(1) > 0
    keep = origin & (middle | final)
    ids, counts, x = ids[keep], counts[keep], x[keep]
    raw = args.archive / "larry-source"
    meta = pd.read_csv(raw / "metadata.txt.gz", sep="\t")
    barcodes = mmread(raw / "clone_matrix.mtx.gz").tocsc()
    owners = np.full(len(meta), -1)
    unique = np.diff(barcodes.indptr) == 1
    owners[unique] = barcodes.indices[barcodes.indptr[:-1][unique]]
    invited = np.full(barcodes.shape[0], -1)
    invited[ids] = np.arange(len(ids))
    rows = np.full(len(meta), -1)
    rows[unique] = invited[owners[unique]]
    day = meta["Time point"].to_numpy()
    cond = meta["Cytokine condition"].to_numpy()
    stage = np.full(len(meta), -1)
    stage[day == 2] = 0
    for s, (d, arm) in enumerate([(4, arms[0]), (4, arms[1]), (6, arms[0]), (6, arms[1])], 1):
        stage[(day == d) & (cond == arm)] = s
    which = np.flatnonzero((rows >= 0) & (stage >= 0))
    index = np.full(len(meta), -1)
    index[which] = np.arange(len(which))
    gene_count = len(np.loadtxt(raw / "gene_names.txt.gz", dtype=str, encoding="utf-8"))
    col = np.full(gene_count, -1)
    col[genes] = np.arange(len(genes))
    values = np.zeros((len(which), len(genes)), dtype=np.float64)
    for i, j, value in larry_panel.chunks():
        take = (index[i] >= 0) & (col[j] >= 0)
        np.add.at(values, (index[i[take]], col[j[take]]), value[take])
    group = rows[which]*5 + stage[which]
    np.testing.assert_array_equal(np.bincount(group, minlength=counts.size).reshape(counts.shape), counts)
    sums = np.zeros((counts.size, len(genes)))
    np.add.at(sums, group, values)
    delta = np.max(np.abs(sums.reshape(x.shape) / np.maximum(counts[:, :, None], 1) - x))
    assert delta < 1e-7, delta
    np.savez_compressed(args.out, x=values, row=rows[which], stage=stage[which], cell=which,
                        clone=ids, gene=genes, counts=counts, mean_error=delta)
    print(dict(cells=len(which), clones=len(ids), max_mean_error=delta), flush=True)


if __name__ == "__main__":
    main()
