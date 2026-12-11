"""Extract matched 24/72 h A549 pseudobulks from the already archived sci-Plex file."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SOURCE = PROJECT / "datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad"
PANEL = PROJECT / "research/v4/r3_deep/round4/wells.npz"


def category(f, key):
    group = f[key]
    return pd.Categorical.from_codes(group["codes"][:], group["categories"].asstr()[:])


def main():
    with np.load(PANEL, allow_pickle=False) as saved:
        genes = saved["genes"]
        expected_hash = str(saved["archive_sha256"])
    with SOURCE.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_hash:
        raise ValueError("Input differs from frozen Round 4 source")
    with h5py.File(SOURCE) as f:
        obs = pd.DataFrame({k: category(f, "obs/"+k) for k in ("cell_line", "perturbation", "plate", "well", "replicate")})
        for col in ("time", "dose_value"):
            obs[col] = f[f"obs/{col}"][:]
        late = obs.loc[(obs.time == 72) & (obs.cell_line == "A549"), "perturbation"].unique()
        selected = obs.loc[(obs.cell_line == "A549") & obs.perturbation.isin(late) & obs.time.isin([24, 72])].dropna()
        cols = ["time", "replicate", "plate", "well", "perturbation", "dose_value"]
        labels, groups = np.unique(selected[cols].astype(str).to_numpy(dtype=str), axis=0, return_inverse=True)
        cells = selected.index.to_numpy()
        ensembl = np.asarray(category(f, "var/ensembl_id"), dtype=str)
        mapped = []
        for g in genes:
            loc, = np.flatnonzero(ensembl == g)
            mapped.append(loc)
        ncols = int(f["X"].attrs["shape"][1])
        data, idx = f["X/data"], f["X/indices"]
        ptr = f["X/indptr"][:]
        totals = np.zeros((len(labels), len(genes)))
        for start in range(0, len(ptr)-1, 2048):
            end = min(start+2048, len(ptr)-1)
            left, right = cells.searchsorted([start, end])
            if right == left:
                continue
            p, q = ptr[start], ptr[end]
            mat = csr_matrix((data[p:q], idx[p:q], ptr[start:end+1]-p), shape=(end-start, ncols))
            rows = mat[cells[left:right]-start]
            lib = np.asarray(rows.sum(axis=1, dtype=np.float64)).ravel()
            if min(lib) <= 0:
                raise ValueError("Empty library among eligible cells")
            reads = rows[:, mapped].toarray()
            np.add.at(totals, groups[left:right], np.log1p(10000 * reads.astype(float) / lib[:, None]))
    count = np.bincount(groups)
    np.savez_compressed(HERE/"wells.npz", labels=labels, mean=totals/count[:, None], count=count,
                        genes=genes, archive_sha256=digest)
    print(json.dumps({"samples": len(labels), "panel": len(genes), "cells": len(cells)}), flush=True)


if __name__ == "__main__":
    main()
