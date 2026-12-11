"""Build an alternative gene panel using only D2 clones outside every paired evaluation."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.archive))
    from larry_panel import chunks

    source = args.archive / "larry-source"
    meta = pd.read_csv(source / "metadata.txt.gz", sep="\t")
    mat = mmread(source / "clone_matrix.mtx.gz").tocsc()
    unique = np.diff(mat.indptr) == 1
    clone = np.full(len(meta), -1)
    clone[unique] = mat.indices[mat.indptr[:-1][unique]]
    with np.load(args.archive / "larry.npz") as old:
        ids, arms, split, count, old_genes = [old[k] for k in ("clone", "arms", "split", "count", "gene")]
    paired = ((count[:, [0, 1, 2]] > 0).all(1) | (count[:, [0, 3, 4]] > 0).all(1))
    day = meta["Time point"].to_numpy()
    arm = meta["Cytokine condition"].to_numpy()
    stage = np.full(len(meta), -1)
    stage[day == 2] = 0
    for s, (d, a) in enumerate([(4, arms[0]), (4, arms[1]), (6, arms[0]), (6, arms[1])], 1):
        stage[(day == d) & (arm == a)] = s
    row = np.full(mat.shape[0], -1)
    row[ids] = np.arange(len(ids))
    valid = unique & (stage >= 0)
    np.testing.assert_array_equal(np.bincount(5*row[clone[valid]]+stage[valid],
        minlength=5*len(ids)).reshape(-1, 5), count)
    select = unique & (day == 2) & ~np.isin(clone, ids[paired])
    genes = np.loadtxt(source / "gene_names.txt.gz", dtype=str, encoding="utf8")
    abundance = np.zeros(len(genes))
    for i, j, value in chunks():
        use = select[i]
        abundance += np.bincount(j[use], weights=value[use], minlength=len(genes))
    allowed = np.array([not name.lower().startswith(("mt-", "rpl", "rps")) for name in genes])
    chosen = np.argsort(-np.where(allowed, abundance, -np.inf), kind="stable")[:128]
    lookup = np.full(len(genes), -1)
    lookup[chosen] = np.arange(len(chosen))
    sums = np.zeros((5*len(ids), len(chosen)))
    for i, j, value in chunks():
        use = valid[i] & (lookup[j] >= 0)
        idx = i[use]
        np.add.at(sums, (5*row[clone[idx]]+stage[idx], lookup[j[use]]), value[use])
    x = sums.reshape(len(ids), 5, -1)/np.maximum(count[:, :, None], 1)
    np.savez_compressed(args.out, x=x, count=count, gene=genes[chosen], gene_idx=chosen,
                        clone=ids, split=split, arms=arms)
    receipt = dict(paired=int(paired.sum()), selection_cells=int(select.sum()),
                   selection_clones=int(len(np.unique(clone[select]))),
                   overlap_with_historical_genes=len(set(genes[chosen]) & set(old_genes)))
    args.out.with_suffix(".json").write_text(json.dumps(receipt, indent=2))
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
