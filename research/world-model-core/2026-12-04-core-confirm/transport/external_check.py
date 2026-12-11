"""Freeze external 0 h forecasts and score 48 h observations in separate commands."""
import csv
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from transport import ARCHIVE, forecast, normalized, save, sha


HERE = Path(__file__).resolve().parent
OLD = Path("/root/autodl-tmp/lcw_innovation15_external.fUSAbDbx")
sys.path.insert(0, str(OLD))
import external as archive


def samples(label):
    data = {}
    with gzip.open(HERE / (label + "_series_matrix.txt.gz"), "rt") as stream:
        for line in stream:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith(("!Sample_title", "!Sample_geo_accession")):
                key, *v = next(csv.reader([line], delimiter="\t"))
                data[key] = v
    return list(zip(data["!Sample_geo_accession"], data["!Sample_title"]))


def measured(label, h):
    if label in archive.ARRAYS:
        previous = Path.cwd()
        try:
            os.chdir(OLD)
            return archive.read_array(label, h)
        finally:
            os.chdir(previous)
    tag = f"{h}h sample," if label == "GSE76131" else f"SGBS_day{h//24}_batch1_"
    ids = [k for k, v in samples(label) if v.startswith(tag)]
    if label == "GSE76131":
        assert len(ids) == 3
        matrix = pd.read_csv(HERE / (label + "_series_matrix.txt.gz"), sep="\t", comment="!",
                             usecols=["ID_REF", *ids], index_col="ID_REF")
        path = OLD / "GPL10558.annot.gz"
        with gzip.open(path, "rt") as stream:
            skip = next(i for i, line in enumerate(stream) if line.startswith("ID\t"))
        ann = pd.read_csv(path, sep="\t", skiprows=skip, comment="!", dtype=str,
                          usecols=["ID", "Gene symbol"]).dropna().drop_duplicates()
        ann = ann[ann["Gene symbol"].str.fullmatch(r"[A-Za-z0-9_.-]+")]
        mapping = ann[~ann.ID.duplicated(False)].set_index("ID")["Gene symbol"]
    else:
        assert len(ids) == 2
        matrix = pd.read_csv(HERE / "GSE178795_TPM.gz", sep="\t", usecols=["GeneID", *ids], index_col="GeneID")
        ann = pd.read_csv(OLD / "gene_ids.gz", sep="\t", usecols=["GeneID", "Symbol"],
                          dtype=str).dropna().drop_duplicates()
        mapping = ann[~ann.GeneID.duplicated(False)].set_index("GeneID").Symbol
    return matrix.groupby(matrix.index.astype(str).map(mapping)).median()


def freeze():
    studies = ["GSE119593", "GSE37836", "GSE76131", "GSE178795"]
    d = Path("ext-lock")
    d.mkdir(exist_ok=False)
    origin = [measured(s, 0) for s in studies]
    source = np.load(ARCHIVE / "adipose.npz")
    genes = np.array(sorted(set(source["genes"]).intersection(*(x.index for x in origin))))
    ix = pd.Index(source["genes"]).get_indexer(genes)
    native = source["rep_native"][..., ix]
    good = np.isfinite(native).all(-1)
    assert np.array_equal(good, np.isfinite(native).any(-1))
    rank = np.full(native.shape, np.nan)
    rank[good] = (rankdata(native[good], axis=-1)-1)/(len(genes)-1)
    x = np.nanmean(rank, axis=2)
    q = np.stack([archive.rank_mean(f, genes.tolist()) for f in origin])
    for panel in ("dynamic", "hash"):
        pred, cfg, use = forecast(x, genes, q, panel)
        np.savez_compressed(d / (panel+".npz"), **pred, genes=genes[use])
        save(d / (panel+"-params.json"), cfg)
    save(d / "origins.json", {"studies": studies, "origin_GSM": [f.columns.tolist() for f in origin],
                              "background": genes.tolist()})
    save(d / "hash.json", {p.name: sha(p.read_bytes()) for p in sorted(d.iterdir())})


def score():
    d = Path("ext-lock")
    for name, digest in json.loads((d / "hash.json").read_text()).items():
        assert sha((d/name).read_bytes()) == digest
    origins = json.loads((d / "origins.json").read_text())
    studies, genes = origins["studies"], origins["background"]
    frames = [measured(s, 48) for s in studies]
    y = np.stack([archive.rank_mean(f, genes) for f in frames])
    results = {}
    for panel in ("dynamic", "hash"):
        p = np.load(d / (panel+".npz"))
        y0 = normalized(y[:, pd.Index(genes).get_indexer(p["genes"][:64])])
        np.save(d / (panel+"-observed.npy"), y0)
        results[panel] = {m: np.sqrt(np.mean((p[m]-y0)**2, axis=-1)).tolist() for m in p.files if m != "genes"}
    save(Path("external-summary.json"), {"studies": studies, "n_background": len(genes),
        "endpoints": [f.columns.tolist() for f in frames], "rmse": results,
        "inputs": {p.name: sha(p.read_bytes()) for p in [
            ARCHIVE / "adipose.npz", HERE / "GSE178795_TPM.gz", HERE / "GSE76131_series_matrix.txt.gz",
            HERE / "GSE178795_series_matrix.txt.gz", OLD / "gene_ids.gz", OLD / "GPL10558.annot.gz",
            OLD / "GPL6884.annot.gz", OLD / "GSE119593_series_matrix.txt.gz", OLD / "GSE37836_series_matrix.txt.gz"]}})


if __name__ == "__main__":
    {"freeze": freeze, "score": score}[sys.argv[1]]()
