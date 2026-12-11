"""Extract measured off-grid RNA snapshots excluded from all fits."""

import argparse
import gzip
import io
import json
import re
import tarfile
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
from scipy.io import mmread


EXTRA = (8.25, 8.5, 8.75, 9, 9.5, 10.5, 11, 11.5, 12.5, 13, 13.5, 14,
         14.5, 15, 15.5, 16.5, 17, 17.5, 18)


def bytes_of(archive, name):
    with archive.extractfile(name) as file:
        return file.read()


def read_dense(archive, name):
    with h5py.File(io.BytesIO(bytes_of(archive, name)), "r") as file:
        data = file["mm10"]
        matrix = sparse.csr_matrix((data["data"][:], data["indices"][:], data["indptr"][:]),
                                   shape=tuple(data["shape"][:][::-1]))
        return matrix, data["genes"][:].astype("U")


def read_pilot(archive, name):
    with gzip.GzipFile(fileobj=io.BytesIO(bytes_of(archive, name))) as file:
        matrix = mmread(file).T.tocsr()
    members = name.replace(".matrix.mtx.gz", ".genes.tsv.gz")
    contents = gzip.decompress(bytes_of(archive, members)).decode()
    return matrix, np.array([line.split("\t")[0] for line in contents.splitlines()])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    dense = re.compile(r"(GSM\d+)_D(\d+(?:\.\d+)?)_(2i|serum)_(C[12])_gene_bc_mat\.h5")
    pilot = re.compile(r"(GSM\d+)_D(9|11)(?:-([12]))?-(2i)\.matrix\.mtx\.gz")
    entries = []
    for run, filename, pattern in (("dense", "GSE115943_RAW.tar", dense),
                                   ("pilot", "GSE106340_RAW.tar", pilot)):
        with tarfile.open(args.raw / filename) as archive:
            for name in archive.getnames():
                match = pattern.fullmatch(name)
                if match is None:
                    continue
                sample, time, action, aliquot = match.groups()
                day = float(time)
                if day not in EXTRA:
                    continue
                if run == "pilot":
                    action, aliquot = aliquot, action or "single"
                    matrix, genes = read_pilot(archive, name)
                else:
                    matrix, genes = read_dense(archive, name)
                depth = np.asarray(matrix.sum(axis=1)).ravel()
                selected = depth >= 500
                matrix = matrix[selected].astype(float)
                matrix.data *= np.repeat(1e4 / depth[selected], np.diff(matrix.indptr))
                matrix.data = np.log1p(matrix.data).astype(np.float32)
                sparse.save_npz(args.out / f"{sample}.npz", matrix)
                np.save(args.out / f"{sample}_genes.npy", genes, allow_pickle=False)
                entries.append({"sample": sample, "run": run, "day": day, "action": action,
                                "aliquot": aliquot, "cells": int(selected.sum()), "member": name})
    assert len(entries) == 79 and len({e["sample"] for e in entries}) == 79
    (args.out / "manifest.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
