"""Extract raw count libraries at shared Waddington-OT schedule points."""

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


PREFIX = (0, 2, 4, 6, 8)
FUTURE = (10, 12, 16)
ACCESSIONS = {"pilot": "GSE106340", "dense": "GSE115943"}


def raw_bytes(archive, member):
    with archive.extractfile(member) as file:
        return file.read()


def pilot_libraries(archive):
    pattern = re.compile(r"(GSM\d+_D(\d+)(?:-(\d+))?(?:-(2i|serum))?)\.matrix\.mtx\.gz$")
    for member in archive.getnames():
        match = pattern.fullmatch(member)
        if match is None:
            continue
        stem, day_text, aliquot, action = match.groups()
        day = int(day_text)
        if day not in (PREFIX if action is None else FUTURE):
            continue
        with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes(archive, member))) as file:
            matrix = mmread(file).T.tocsr()
        contents = gzip.decompress(raw_bytes(archive, stem + ".genes.tsv.gz")).decode()
        genes = np.array([line.split("\t")[0] for line in contents.splitlines()])
        yield member, day, action or "Dox", aliquot or "single", genes, matrix


def dense_libraries(archive):
    pattern = re.compile(r"GSM\d+_D(\d+)_(Dox|2i|serum)_(C[12])_gene_bc_mat\.h5$")
    for member in archive.getnames():
        match = pattern.fullmatch(member)
        if match is None:
            continue
        day, action, aliquot = match.groups()
        day = int(day)
        if day not in (PREFIX if action == "Dox" else FUTURE):
            continue
        with h5py.File(io.BytesIO(raw_bytes(archive, member)), "r") as file:
            group = file["mm10"]
            matrix = sparse.csr_matrix(
                (group["data"][:], group["indices"][:], group["indptr"][:]),
                shape=tuple(group["shape"][:][::-1]),
            )
            genes = group["genes"][:].astype("U")
        yield member, day, action, aliquot, genes, matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    catalog = []
    for run, read_libraries in (("pilot", pilot_libraries), ("dense", dense_libraries)):
        accession = ACCESSIONS[run]
        with tarfile.open(args.data / f"{accession}_RAW.tar", "r") as archive:
            for name, day, action, aliquot, genes, matrix in read_libraries(archive):
                gsm = name.split("_")[0]
                depth = np.asarray(matrix.sum(axis=1)).ravel()
                keep = depth >= 500
                filtered = matrix[keep].astype(np.float64)
                filtered.data *= np.repeat(1e4 / depth[keep], np.diff(filtered.indptr))
                filtered.data = np.log1p(filtered.data).astype(np.float32)
                assert len(genes) == filtered.shape[1] and len(np.unique(genes)) == len(genes)
                sparse.save_npz(args.out / f"{gsm}.npz", filtered)
                np.save(args.out / f"{gsm}_genes.npy", genes, allow_pickle=False)
                catalog.append({
                    "sample": gsm, "run": run, "accession": accession, "day": day, "action": action,
                    "aliquot": aliquot, "member": name, "cells_raw": len(depth), "cells": int(keep.sum()),
                    "genes": len(genes),
                })
    assert len(catalog) == 39, [(r, sum(s["run"] == r for s in catalog)) for r in ACCESSIONS]
    (args.out / "manifest.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
