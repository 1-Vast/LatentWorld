"""Build compact train-defined feature panels from paired count matrices."""

import argparse
import json
from functools import reduce

import h5py
import numpy as np

from acquire import PBMC, ROOT, SC_TIE, digest


RESEARCH = ROOT.parents[1]
SOURCE_PATHS = {
    "cuomo": "2026-12-01-server-rollout/inputs/cuomo.npz",
    "jerber": "2026-12-01-partial-observation/intervals/jerber_means.npz",
    "bmmc": "2026-12-02-joint-dynamics/state/bmmc.npz",
}


EXTERNAL = {name: RESEARCH / SOURCE_PATHS[name] for name in ("cuomo", "jerber")}


def index_map(keys, panel):
    lookup = {key: i for i, key in enumerate(panel)}
    return np.array([lookup.get(key, -1) for key in keys], dtype=np.int32)


class TenX:
    def __init__(self, path, sample, split, seed=6112):
        self.path, self.sample = path, sample
        self.file = h5py.File(path, "r")
        self.g = self.file["matrix"]
        var = self.g["features"]
        ids, names, kind = (var[k].asstr()[:] for k in ("id", "name", "feature_type"))
        self.genes = np.asarray([key.split(".", 1)[0] if t == "Gene Expression" else ""
                                 for key, t in zip(ids, kind)])
        self.symbol = dict(zip(self.genes, names))
        self.atac = np.full(len(ids), "", dtype="U35")
        for i in np.flatnonzero(kind == "Peaks"):
            chrom, _, interval = ids[i].partition(":")
            start, end = map(int, interval.split("-"))
            bucket = (start + end) // 10_000
            self.atac[i] = f"{chrom}:{5_000 * bucket}"
        cells = self.g["barcodes"].asstr()[:]
        assert len(cells) == len(set(cells))
        self.total_cells = len(cells)
        rng = np.random.default_rng(seed)
        if isinstance(split, str):
            self.rows = np.sort(rng.choice(len(cells), min(1024, len(cells)), replace=False))
            self.split = np.repeat(split, len(self.rows))
        else:
            self.rows, self.split = np.arange(len(cells)), np.full(len(cells), "train", dtype="U8")
            randomized = rng.permutation(len(cells))
            self.split[randomized[len(cells)//2:3*len(cells)//4]] = "dev"
            self.split[randomized[3*len(cells)//4:]] = "test"
        self.barcode = np.array([f"{sample}:{cell}" for cell in cells[self.rows]])

    def views(self, genes, peaks, train_only=False, want_moments=False):
        mappings = (index_map(self.genes, genes), index_map(self.atac, peaks))
        kinds = (self.genes != "", self.atac != "")
        out = []
        keys = (genes, peaks)
        mask = self.split == "train" if train_only else np.ones(len(self.rows), dtype=bool)
        rows = self.rows[mask]
        offsets = self.g["indptr"][:]
        arrays = (self.g["indices"], self.g["data"])
        for coords in keys:
            if want_moments:
                out.append((np.zeros(len(coords)), np.zeros(len(coords))))
            else:
                out.append(np.zeros((len(rows), len(coords)), dtype=np.float32))

        for left in range(0, len(rows), 64):
            group = rows[left:left + 64]
            a, b = offsets[group[0]], offsets[group[-1] + 1]
            features, counts = (arr[a:b] for arr in arrays)
            for pos, row in enumerate(group, left):
                idx = slice(offsets[row] - a, offsets[row + 1] - a)
                feature, count = features[idx], counts[idx]
                for i, (kind, mapping, dest) in enumerate(zip(kinds, mappings, out)):
                    denom = count[kind[feature]].sum()
                    if denom <= 0:
                        continue
                    projected = mapping[feature]
                    used = projected >= 0
                    value = np.bincount(projected[used], count[used], minlength=len(keys[i]))
                    y = np.log1p(10_000.0 * value / denom)
                    if want_moments:
                        dest[0][:] += y
                        dest[1][:] += y*y
                    else:
                        dest[pos] = y
        return out


def choose_features(samples, n_genes=256, n_peaks=128):
    train = [sample for sample in samples if (sample.split == "train").any()]
    common = lambda key: sorted(set.intersection(*(set(getattr(s, key))-{''} for s in train)))
    genes, peaks = common("genes"), common("atac")
    total = sum((s.split == "train").sum() for s in train)
    shapes = [np.zeros((2, len(panel))) for panel in (genes, peaks)]
    for sample in train:
        for target, (one, two) in zip(shapes, sample.views(genes, peaks, train_only=True, want_moments=True)):
            target[0] += one
            target[1] += two

    def select(ids, acc, n):
        var = acc[1]/total - (acc[0]/total)**2
        return [ids[i] for i in np.argsort(-var, kind="stable")[:n]]

    return select(genes, shapes[0], n_genes), select(peaks, shapes[1], n_peaks)


def write_pair(name, samples, genes, peaks):
    x, y = (np.concatenate(column) for column in zip(*(s.views(genes, peaks) for s in samples)))
    sample = np.concatenate([np.repeat(s.sample, len(s.rows)) for s in samples])
    barcode = np.concatenate([s.barcode for s in samples])
    split = np.concatenate([s.split for s in samples])
    assert len(barcode) == len(set(barcode)) and len(x) == len(y) == len(split)
    symbols = [samples[0].symbol.get(gene, gene) for gene in genes]
    path = ROOT / "data" / f"{name}.npz"
    np.savez_compressed(path, x=x, a=y, gene=genes, symbol=symbols, feature=peaks,
                        split=split, group=sample, barcode=barcode, modality="ATAC_5kb_bins")
    info = {"sha256": digest(path, "sha256"), "rna_dim": len(genes), "aux_dim": len(peaks),
            "files": [{"file": s.path.name, "eligible_cells": s.total_cells, "sample": s.sample,
                       "splits": {sp: int(np.sum(s.split == sp)) for sp in sorted(set(s.split))},
                       "atac_bins_observed": len(set(s.atac)&set(peaks)),
                       "rna_features_observed": len(set(s.genes)&set(genes))} for s in samples]}
    print(name, x.shape, y.shape, info, flush=True)
    return info


def human_panel(sample):
    datasets = []
    for path in EXTERNAL.values():
        with np.load(path, allow_pickle=False) as data:
            datasets.append(set(data["gene"]))
    return sorted(reduce(set.intersection, [set(sample.genes), *datasets]) - {""})


def bmmc():
    source = RESEARCH / SOURCE_PATHS["bmmc"]
    with np.load(source, allow_pickle=False) as data:
        x, a = data["rna"], data["adt"]
        group = np.char.add(np.char.add(data["site"], ":"), data["donor"])
        held = data["site"] == "site4"
        dev = data["site"] == "site3"
        shared_donor = np.isin(data["donor"], data["donor"][held])
        keep = ~(shared_donor & ~held)
        split = np.where(held, "test", np.where(dev, "dev", "train"))[keep]
        x, a, group = x[keep], a[keep], group[keep]
        ix = np.argsort(-x[split == "train"].var(0), kind="stable")[:256]
        rna = x[:, ix]
        gene = data["genes"][ix]
        sample = data["rows"][keep].astype(str)
        keys = data["proteins"]
    path = ROOT / "data" / "bmmc.npz"
    np.savez_compressed(path, x=rna, a=a, gene=gene, symbol=gene, feature=keys, split=split,
                        group=group, barcode=sample, modality="ADT_protein")
    return {"source": SOURCE_PATHS["bmmc"], "source_sha256": digest(source, "sha256"),
            "sha256": digest(path, "sha256"), "n": len(rna),
            "groups_by_split": {s: sorted(set(group[split == s])) for s in sorted(set(split))}}


def build(names):
    result = {}
    if "sctie" in names:
        by_day = {"2-1": "train", "2-2": "train", "2-3": "dev", "4-1": "train", "4-2": "dev",
                  "6-1": "test", "6-2": "test"}
        samples = [TenX(ROOT / "data" / f"GSM{gsm}_Day_{label}_filtered_feature_bc_matrix.h5", label,
                        by_day[label]) for gsm, label, _ in SC_TIE]
        try:
            result["sctie"] = write_pair("sctie", samples, *choose_features(samples))
        finally:
            for sample in samples:
                sample.file.close()
    if "pbmc" in names:
        sample = TenX(ROOT / "data" / f"{PBMC}_filtered_feature_bc_matrix.h5", "PBMC3k", None)
        try:
            genes, peaks = choose_features([sample])
            result["pbmc"] = write_pair("pbmc", [sample], genes, peaks)
            result["pbmc_transfer"] = write_pair("pbmc_transfer", [sample], human_panel(sample), peaks)
        finally:
            sample.file.close()
    if "bmmc" in names:
        result["bmmc"] = bmmc()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", nargs="*", default=["sctie", "pbmc", "bmmc"])
    args = parser.parse_args()
    receipt = ROOT / "evidence" / "panels.json"
    old = json.loads(receipt.read_text()) if receipt.exists() else {}
    old.update(build(args.panel))
    receipt.write_text(json.dumps(old, indent=2) + "\n")
