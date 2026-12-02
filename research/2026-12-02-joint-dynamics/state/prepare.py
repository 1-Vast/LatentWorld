"""Extract a deterministic, library-normalized GSE194122 CITE-seq panel."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(source, target):
    rng = np.random.default_rng(20261202)
    with h5py.File(source, "r") as f:
        obs, var = f["obs"], f["var"]
        site = obs["__categories/Site"].asstr()[:][obs["Site"][:]].astype(str)
        donor = obs["DonorID"][:].astype(str)
        groups = np.char.add(np.char.add(site, "/"), donor)
        rows = np.sort(np.concatenate([
            rng.choice(np.flatnonzero(groups == g), 400, replace=False) for g in np.unique(groups)
        ]))
        names = var["_index"].asstr()[:].astype(str)
        modality = var["__categories/feature_types"].asstr()[:][var["feature_types"][:]]
        genes, proteins = np.flatnonzero(modality == "GEX"), np.flatnonzero(modality == "ADT")
        selected = genes[np.argsort(names[genes], kind="stable")[::5]]
        counts = f["layers/counts"]
        ptr = counts["indptr"][:]
        expr, adt = [], []
        for start in range(0, len(donor), 1024):
            end = min(len(donor), start + 1024)
            take = rows[(rows >= start) & (rows < end)] - start
            if not len(take):
                continue
            lo, hi = ptr[[start, end]]
            matrix = csr_matrix((counts["data"][lo:hi], counts["indices"][lo:hi],
                                 ptr[start:end+1] - lo), shape=(end-start, len(names)))[take]
            for out, selected_cols, all_cols, size in ((expr, selected, genes, 10000),
                                                      (adt, proteins, proteins, 1000)):
                total = np.asarray(matrix[:, all_cols].sum(axis=1))
                assert np.all(total > 0)
                out.append(np.log1p(size * matrix[:, selected_cols].toarray().astype(np.float64)
                                    / total).astype(np.float32))
    np.savez_compressed(target, rna=np.concatenate(expr), adt=np.concatenate(adt),
                        site=site[rows], donor=donor[rows], rows=rows,
                        genes=names[selected], proteins=names[proteins])
    return dict(input_sha256=digest(source), panel_sha256=digest(target), sites=4,
                source_rows=len(donor), cells=len(rows), genes=len(selected), proteins=len(proteins))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "panel", "receipt"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    a.receipt.write_text(json.dumps(prepare(a.source, a.panel), indent=2) + "\n", encoding="utf-8")
