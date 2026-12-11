"""Extract the publisher's contemporaneous RNA and chromVAR values by exact cell ID."""

import json
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from acquire import ROOT, digest
from figshare_range import FigshareFile


# Figshare v1, article 29169602. Numbers are supplied registry sizes.
SAMPLES = [
    ("Arid1aHomoC2", "train", (54909998, 1_150_240_198), (54896084, 24_397_852)),
    ("Arid1aHomoM1", "dev", (54910004, 1_187_951_924), (54896087, 22_830_060)),
    ("Arid1aHetM3", "test", (54909992, 1_040_749_724), (54896078, 23_303_832)),
]


def features(group):
    return np.asarray(group["var/_index"].asstr()[:], dtype=str)


def source_receipt(handle, remote):
    return {"file_id": remote.key, "source_bytes": remote.size,
            "ranged_bytes": remote.bytes, "sha256_by_range": remote.receipts.copy(),
            "hdf_shape": list(handle["X"].shape) if isinstance(handle["X"], h5py.Dataset)
            else list(map(int, handle["X"].attrs["shape"]))}


def read_sample(sample):
    name, split, rna, motif = sample
    cache = ROOT / "data" / f"slices-{name}.npz"
    status = ROOT / "data" / f"slices-{name}.json"
    fields = ("x", "a", "genes", "motifs", "cells")
    if cache.exists() and status.exists():
        receipt = json.loads(status.read_text())
        assert receipt["sample_sha256"] == digest(cache, "sha256")
        print(name, "using verified paired slice", flush=True)
        with np.load(cache, allow_pickle=False) as saved:
            moved = {k: saved[k] for k in fields}
        return {"name": name, "split": split, **moved, "receipts": receipt["receipts"]}
    print(name, "start", flush=True)
    with FigshareFile(*rna, block=2**22, limit=65_000_000) as source, h5py.File(source, "r") as data:
        obs = np.asarray(data["obs/_index"].asstr()[:], dtype=str)
        gene = features(data)
        row = np.sort(np.random.default_rng(6112).choice(len(obs), 1024, replace=False))
        x = data["X"]
        assert x.attrs["encoding-type"] == "csr_matrix"
        mat = csr_matrix((x["data"][:], x["indices"][:], x["indptr"][:]),
                         shape=tuple(x.attrs["shape"]))[row].toarray().astype(np.float32)
        rna_receipt = source_receipt(data, source)
        print(name, rna_receipt["ranged_bytes"], "RNA bytes", flush=True)
    with FigshareFile(*motif, block=2**22, limit=28_000_000) as source, h5py.File(source, "r") as data:
        motif_obs = np.asarray(data["obs/_index"].asstr()[:], dtype=str)
        assert len(obs) == len(set(obs)) and len(motif_obs) == len(set(motif_obs))
        assert set(obs) == set(motif_obs)
        lookup = {key: i for i, key in enumerate(motif_obs)}
        motif_rows = np.array([lookup[key] for key in obs[row]])
        order = np.argsort(motif_rows)
        a = data["X"][motif_rows[order]][np.argsort(order)].astype(np.float32)
        keys = features(data)
        assert len(keys) == len(set(keys)) and len(gene) == len(set(gene))
        motif_receipt = source_receipt(data, source)
    print(name, len(obs), mat.shape, a.shape, motif_receipt["ranged_bytes"], "motif bytes", flush=True)
    moved = {"x": mat, "a": a, "genes": gene, "motifs": keys, "cells": np.char.add(f"{name}:", obs[row])}
    receipts = [rna_receipt, motif_receipt]
    np.savez_compressed(cache, **moved)
    status.write_text(json.dumps({"sample_sha256": digest(cache, "sha256"), "receipts": receipts}))
    return {"name": name, "split": split, **moved, "receipts": receipts}


def prepare():
    with ProcessPoolExecutor(max_workers=3) as pool:
        batches = list(pool.map(read_sample, SAMPLES))
    train = batches[0]

    def cols(key, array, limit=None):
        common = sorted(set.intersection(*(set(sample[key]) for sample in batches)))
        if limit:
            var = dict(zip(train[key], train[array].var(0)))
            common = sorted(common, key=lambda g: (-var[g], g))[:limit]
        return common

    genes, motifs = cols("genes", "x", 256), cols("motifs", "a", 128)
    for batch in batches:
        for key, array, panel in [("genes", "x", genes), ("motifs", "a", motifs)]:
            source = {gene: i for i, gene in enumerate(batch[key])}
            batch[array] = batch[array][:, [source[v] for v in panel]]
    out = ROOT / "data" / "dynavelo_motif.npz"
    np.savez_compressed(out, x=np.concatenate([b["x"] for b in batches]),
                        a=np.concatenate([b["a"] for b in batches]),
                        split=np.repeat([b["split"] for b in batches], 1024),
                        group=np.repeat([b["name"] for b in batches], 1024),
                        barcode=np.concatenate([b["cells"] for b in batches]), gene=genes, symbol=genes,
                        feature=motifs, modality="chromVAR_motif_deviation")
    data = {"source": "https://doi.org/10.6084/m9.figshare.29169602.v1", "sha256": digest(out, "sha256"),
            "n_genes": len(genes), "n_motif": len(motifs), "sample_receipts":
            {b["name"]: {"split": b["split"], "assets": b["receipts"]} for b in batches}}
    (ROOT / "evidence" / "motif-ranges.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
