"""Recover the original ADT counts for the previously fixed BMMC rows."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.sparse import csr_matrix


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PREVIOUS = HERE.parents[1] / "2026-12-02-joint-dynamics" / "state"
SOURCE = PROJECT / "datatset" / "BMMC CITE-seq" / "GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad.gz"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(source):
    with np.load(PREVIOUS / "bmmc.npz") as old, TemporaryDirectory() as tmp:
        old_rows = old["rows"]
        raw = Path(tmp) / "bmmc.h5ad"
        digest = hashlib.sha256()
        with gzip.open(source, "rb") as src, raw.open("wb") as dst:
            for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
                dst.write(chunk)

        prior = json.loads((PREVIOUS / "source.json").read_text(encoding="utf-8"))
        assert digest.hexdigest() == prior["input_sha256"]
        assert sha256(PREVIOUS / "bmmc.npz") == prior["panel_sha256"]
        with h5py.File(raw, "r") as f:
            var = f["var"]
            names = var["_index"].asstr()[:].astype(str)
            modality = var["__categories/feature_types"].asstr()[:][var["feature_types"][:]]
            proteins = np.flatnonzero(modality == "ADT")
            assert np.array_equal(names[proteins], old["proteins"])
            obs = f["obs"]
            site = obs["__categories/Site"].asstr()[:][obs["Site"][:]].astype(str)
            donor = obs["DonorID"][:].astype(str)
            assert np.array_equal(site[old_rows], old["site"])
            assert np.array_equal(donor[old_rows], old["donor"])
            counts = f["layers/counts"]
            ptr = counts["indptr"][:]
            blocks = []
            for start in range(0, len(site), 1024):
                end = min(start + 1024, len(site))
                take = old_rows[(start <= old_rows) & (old_rows < end)] - start
                if not len(take):
                    continue
                lo, hi = ptr[[start, end]]
                matrix = csr_matrix((counts["data"][lo:hi], counts["indices"][lo:hi],
                                     ptr[start:end+1] - lo), shape=(end-start, len(names)))
                blocks.append(matrix[take][:, proteins].toarray())

        adt = np.concatenate(blocks).astype(np.int32)
        assert np.array_equal(adt, np.concatenate(blocks)) and np.all(adt >= 0)
        reproduced = np.log1p(1000 * adt.astype(np.float64) / adt.sum(axis=1, keepdims=True))
        max_error = float(np.max(np.abs(reproduced.astype(np.float32) - old["adt"])))
        assert max_error == 0
        np.savez_compressed(HERE / "adt_counts.npz", counts=adt, rows=old_rows, proteins=old["proteins"])

    return {
        "source_gzip_sha256": sha256(source), "source_h5ad_sha256": digest.hexdigest(),
        "original_panel_sha256": prior["panel_sha256"], "counts_sha256": sha256(HERE / "adt_counts.npz"),
        "cells": adt.shape[0], "proteins": adt.shape[1], "reproduced_original_adt_float32_max_abs": max_error,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    files = extract(parser.parse_args().source)
    (HERE / "source.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
