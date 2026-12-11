"""Aggregate public author-assigned singlets into 96 reported sample slots."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    raw, out = args.raw, args.out
    with gzip.open(next(raw.glob("*complete.csv.gz")), "rt") as f:
        rows = list(csv.DictReader(f))
    calls = {r[""]:r["final"] for r in rows}
    assert len(calls)==len(rows)
    with gzip.open(next(raw.glob("*barcodes*tsv.gz")), "rt") as f:
        cells = [line.strip().removesuffix("-1") for line in f]
    assert len(set(cells))==len(cells) and set(calls)==set(cells)
    with gzip.open(next(raw.glob("*features*tsv.gz")), "rt") as f:
        genes = [line.split("\t")[0] for line in f]
    assert len(set(genes))==len(genes)
    group = np.array([int(calls[c][3:])-1 if calls[c].startswith("Bar") else -1 for c in cells])
    counts = np.zeros((96,len(genes)),dtype=np.int64)
    matrix = next(raw.glob("*mtx.gz"))
    with gzip.open(matrix, "rt") as f:
        line = next(f)
        while line.startswith("%"):
            line = next(f)
        ng, ncell, nnz = map(int,line.split())
        assert ng==len(genes) and ncell==len(cells)
        seen = 0
        for chunk in pd.read_csv(f,sep=r"\s+",header=None,chunksize=500000,dtype=np.int32):
            feat,cell,value = chunk.to_numpy().T
            which = group[cell-1]
            ok = which>=0
            np.add.at(counts,(which[ok],feat[ok]-1),value[ok])
            seen += len(chunk)
        assert seen==nnz
    n = np.bincount(group[group>=0],minlength=96)
    np.savez_compressed(out/"iris_condition_counts.npz",counts=counts,n=n,genes=np.array(genes))
    audit = dict(matrix_shape=[ng,ncell], nonzero=nnz, singlets=int(n.sum()), unique_cells=len(cells),
                 doublets=list(calls.values()).count("Doublet"), negative=list(calls.values()).count("Negative"),
                 group_counts=n.tolist(), sources=json.loads((raw/"files.json").read_text()))
    (out/"iris_sources.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
