"""A third lineage study: features D6 cell expression, endpoints D28 clone counts."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix


def csr(group):
    return csr_matrix((group["data"][:], group["indices"][:], group["indptr"][:]), shape=group.attrs["shape"])


def read_label(obs, key):
    codes = obs[key][:]
    assert (codes >= 0).all()
    return obs["__categories"][key][:].astype(str)[codes]


def make(day):
    d = Path("biddy")
    src = d / "data.h5ad"
    with h5py.File(src) as h:
        obs = h["obs"]
        x = csr(h["X"])
        gene = h["var/_index"][:].astype(str)
        t = read_label(obs, "time_info")
        state = read_label(obs, "state_info")
        # One ancestor at D0 defines the independent biological cluster.
        ancestor = csr(h["obsm/X_clone_D0"])
    assert np.all(np.asarray((ancestor != 0).sum(1)).ravel() <= 1)
    assert set(np.unique(state)) == {"Failed", "Others", "Reprogrammed"}
    early = t == f"Day{day}"
    late = t == "Day28"
    cl = ancestor.astype(bool).astype(float)
    g_early = cl[early].T.tocsr()
    n_early = np.asarray(g_early.sum(axis=1)).ravel().astype(int)
    states = np.array(["Failed", "Others", "Reprogrammed"])
    fate = np.asarray(cl[late].T @ (state[late, None] == states)).astype(int)
    use = (n_early >= 1) & (fate.sum(1) >= 2)
    early_x = x[early].tocsr().astype(float)
    # CoSpar supplies normalized unsmoothed gene expression. Preserve its
    # fractional values; a cellular log transform precedes clonal averaging.
    early_x.data = np.log1p(early_x.data)
    feat = (g_early[use] @ early_x).toarray() / n_early[use, None]
    ids = np.flatnonzero(use)
    split = np.array([int.from_bytes(hashlib.sha256(f"Biddy2018-D0-{i}".encode()).digest()[:8], "big") % 5 for i in ids])
    out = d / f"day{day}-day28-D0.npz"
    np.savez_compressed(out, x=feat.astype(np.float32), genes=gene, ids=ids, y=fate[use], fate_names=states,
                        n_early=n_early[use], fold=split)
    summary = {"dataset": "GSE99915", "source_url": "https://wangshouwen.lab.westlake.edu.cn/app/filebrowser/api/public/dl/rLFbKIvS/CellTagging_adata_preprocessed.h5ad",
               "h5ad_bytes": src.stat().st_size, "h5ad_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
               "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "n_clones": int(use.sum()),
               "early": int(n_early[use].sum()), "late": int(fate[use].sum()), "fates": states.tolist(),
               "n_by_fate": fate[use].sum(0).tolist(), "n_per_fold": np.bincount(split, minlength=5).tolist(),
               "late_per_clone": {"min": int(fate[use].sum(1).min()), "median": float(np.median(fate[use].sum(1))), "max": int(fate[use].sum(1).max())},
               "n_genes": len(gene), "cells": int(len(t)), "total_early": int(early.sum()), "total_late": int(late.sum()),
               "exclusions": "No D13 or D3 subdivision, no reference fate bias, no trajectory labels, no CoSpar embedding. D28 Other is a measured third category."}
    (d/f"summary-day{day}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    for day in (6, 9, 12):
        make(day)
