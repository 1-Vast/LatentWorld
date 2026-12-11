"""Load the official Wei sci-Plex3 panel and score held-line predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


ARCHIVE = Path("/root/autodl-tmp/lcw_multistream_20261203/ood")


def fingerprint(path, algorithm):
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


class PaperPanel:
    """A fold exposes only other lines' treated rows and the held line's vehicles."""
    def __init__(self, root=ARCHIVE):
        self.root = Path(root)
        self.obs = np.load(self.root / "obs.npz", allow_pickle=False)
        self.expression = np.load(self.root / "y.npy", mmap_mode="r")
        self.cell = self.obs["condition1"]
        self.action = self.obs["condition2"]
        self.lines = sorted(set(self.cell))
        self.drugs = sorted(set(self.action) - {"control"})
        self.labels = np.array([(g, a) for g in self.lines for a in self.drugs])
        self.genes = np.load(self.root / "official/sciplex-axis.npz")["corrected"]
        self.validated = np.flatnonzero(self.genes != "")

    def overlap(self, encoder_genes):
        available = {g: i for i, g in enumerate(self.genes) if g}
        pairs = [(available[g], j) for j, g in enumerate(encoder_genes) if g in available]
        return np.asarray(pairs, dtype=int).reshape(-1, 2).T

    def fold(self, held):
        if held not in self.lines:
            raise ValueError("unknown held cell line")
        return np.flatnonzero(self.cell != held), np.flatnonzero((self.cell == held) & (self.action == "control"))

    def benchmark(self):
        src, end, baselines = [], [], {}
        for g, a in self.labels:
            source = self.expression[(self.cell == g) & (self.action == "control")].mean(0, dtype=np.float64)
            target = self.expression[(self.cell == g) & (self.action == a)].mean(0, dtype=np.float64)
            archived = np.load(self.root / "baseline" / f"{g}-{a}.npz")
            np.testing.assert_allclose(source, archived["control"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(target, archived["true"], rtol=0, atol=1e-12)
            src.append(source)
            end.append(target)
            for k in archived.files:
                if k.startswith("pred_"):
                    baselines.setdefault(k[5:], []).append(archived[k])
        return np.asarray(src), np.asarray(end), {k: np.asarray(v) for k, v in baselines.items()}


def score(pred, end, origin, cols, labels):
    p, y, x = (v[:, cols].astype(np.float64) for v in (pred, end, origin))
    mse = ((p-y)**2).mean(1)
    dp, dy = p-x, y-x
    dp -= dp.mean(1, keepdims=True)
    dy -= dy.mean(1, keepdims=True)
    scale = np.linalg.norm(dp, axis=1) * np.linalg.norm(dy, axis=1)
    cor = np.divide((dp*dy).sum(1), scale, out=np.full(len(dp), np.nan), where=scale > 0)
    def summary(ids):
        valid = cor[ids][np.isfinite(cor[ids])]
        return dict(n=int(np.sum(ids)), mse=float(mse[ids].mean()), pcc_delta=float(valid.mean()) if len(valid) else None,
                    pcc_count=int(len(valid)))
    return dict(overall=summary(np.ones(len(labels), bool)), by_line={g: summary(labels[:, 0] == g) for g in sorted(set(labels[:, 0]))})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ARCHIVE)
    parser.add_argument("--predictions", type=Path, help="NPZ: labels (27,2), pred (27,5000), original expression units")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    panel = PaperPanel(args.data)
    src, end, baselines = panel.benchmark()
    if args.predictions:
        query = np.load(args.predictions, allow_pickle=False)
        labels = [tuple(row) for row in query["labels"]]
        if len(labels) != len(panel.labels) or set(labels) != set(map(tuple, panel.labels)):
            raise ValueError("supply exactly one prediction per held line and drug")
        if query["pred"].shape != end.shape or not np.isfinite(query["pred"]).all():
            raise ValueError("expected finite (27,5000) predictions")
        baselines["submitted"] = query["pred"][[labels.index(tuple(row)) for row in panel.labels]]
    trusted, _ = panel.overlap(panel.obs["feature"])
    axes = {"official_5000":np.arange(end.shape[1]),"verified_genes":panel.validated,"verified_encoder_overlap":trusted}
    results = {ax:{k:score(p,end,src,idx,panel.labels) for k,p in baselines.items()} for ax, idx in axes.items()}
    with open(panel.root / "official/published.tsv", newline="") as file:
        paper = list(csv.DictReader(file))
    wanted = {f"{a}_{g}" for g, a in panel.labels}
    by_method = {}
    for row in paper:
        if row["DataSet"].lower() == "sciplex3" and row["op"] in wanted:
            by_method.setdefault(row["method"], {})[row["op"]] = row["cor"]
    publication = {}
    for name, values in by_method.items():
        values = [float(v) for v in values.values() if v not in ("NA","NaN","","nan")]
        if len(values) == len(wanted):
            publication[name] = float(np.mean(values))
    raw = panel.root / "official/sciplex.h5ad"
    digest = fingerprint(panel.root / "official/sciplex.h5ad.gz","md5")
    if digest != "963e324e2a1605b4e7c0cf7e36c925ca":
        raise ValueError("official compressed data checksum mismatch")
    with h5py.File(raw) as f:
        for i in range(0,len(panel.expression),256):
            np.testing.assert_array_equal(f["X"][i:i+256], panel.expression[i:i+256])
    packet = dict(archive_md5=digest, baseline_MLP_source_sha256=fingerprint(panel.root/"official/baseMLP.py","sha256"),
                  dataset_shape=list(panel.expression.shape), axes={a:len(ix) for a,ix in axes.items()},
                  labels=panel.labels.tolist(), doses_nM=np.unique(panel.obs["dose_value"]).tolist(),
                  hours=np.unique(panel.obs["time"]).tolist(), authored_PCC_from_per_condition_table=publication,
                  scores=results)
    args.out.write_text(json.dumps(packet,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
