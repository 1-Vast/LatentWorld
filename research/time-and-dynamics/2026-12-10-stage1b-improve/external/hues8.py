"""Prepare a locked 24h+24h cross-study diagnostic from the author's HUES8 S5 RNA."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def prepare(root, axis_path, formal_path, out):
    with axis_path.open() as stream:
        genes = list(csv.DictReader(stream, delimiter="\t"))
    with np.load(formal_path, allow_pickle=False) as formal:
        axis = formal["feature_names"]
        assert [entry["gene_id"] for entry in genes] == axis.tolist()
        role = formal["split"] == "train"
        shared = np.flatnonzero((formal["source_observed"][role] & formal["target_observed"][role]).all(0))
        panel = np.sort(np.random.default_rng(406).choice(shared, 32, replace=False))
    populations = defaultdict(list)
    with gzip.open(root / "GSE114412_Stage_5.all.cell_metadata.tsv.gz", "rt") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            populations[int(row["Differentiation"]), int(row["CellWeek"])].append(row["library.barcode"])
    rng = np.random.default_rng(20261210)
    picks = {}
    bags = {}
    for key, names in sorted(populations.items()):
        chosen = rng.choice(sorted(names), 64, replace=False)
        assert not picks.keys() & set(chosen)
        picks.update({name: (key, i) for i, name in enumerate(chosen)})
        bags[key] = np.zeros((64, len(axis)), dtype=np.float32)
    with gzip.open(root / "GSE114412_Stage_5.raw_indrops_counts.tsv.gz", "rt") as stream:
        symbols = stream.readline().rstrip().split("\t")[1:]
        source_count = Counter(symbols)
        axis_symbols = [entry["gene_symbol"] for entry in genes]
        target_count = Counter(axis_symbols)
        index = {name: i for i, name in enumerate(symbols)}
        mask = np.array([bool(name) and source_count[name] == target_count[name] == 1 for name in axis_symbols])
        columns = [index[name] for name, keep in zip(axis_symbols, mask) if keep]
        for line in stream:
            name, counts = line.split("\t", 1)
            if name not in picks:
                continue
            key, slot = picks.pop(name)
            x = np.fromstring(counts, sep="\t", dtype=np.float32)
            assert len(x) == len(symbols) and x.min() >= 0 and x.sum() > 0
            bags[key][slot, mask] = np.log1p(x[columns] * (10000. / x.sum()))
            if not picks:
                break
        assert not picks
    # Stage-relative starting days 0 and 1 match the training protocol's two complete early windows.
    batches = sorted({key[0] for key in bags})
    starts = [(b, day) for b in batches for day in (0, 1)]
    rows = [(b, day) for b in batches for day in (0, 1, 2)]
    archive = dict(feature_names=axis, source_x=np.stack([bags[b, day] for b, day in rows]),
                   target_x=np.stack([bags[b, day+1] for b, day in rows]),
                   source_valid=np.ones((len(rows), 64), bool), target_valid=np.ones((len(rows), 64), bool),
                   source_observed=np.broadcast_to(mask, (len(rows), len(axis))),
                   target_observed=np.broadcast_to(mask, (len(rows), len(axis))),
                   source_time_hours=np.array([day * 24. for b, day in rows]), elapsed_hours=np.full(len(rows), 24.),
                   group_id=np.array([f"HUES8_S5/batch_{b}" for b, day in rows]), step_index=np.array([day for b,day in rows]),
                   trajectory_id=np.array([f"HUES8_S5/batch_{b}" for b, day in rows]), split=np.full(len(rows),"test"),
                   background_id=np.full(len(rows),"HUES8_S5"),
                   source_id=np.array([f"HUES8_S5/batch_{b}/day_{day}" for b, day in rows]),
                   target_id=np.array([f"HUES8_S5/batch_{b}/day_{day+1}" for b, day in rows]))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "hues8_edges.npz", **archive)
    summary = dict(source="GSE114412", background="HUES8 Stage 5", lineage_count=1, batches=batches,
                   seed=20261210, query_windows=starts, matched_genes=int(mask.sum()),
                   panel_observed=int(mask[panel].sum()), panel_n=32, measured_panel_mask=mask[panel].tolist(),
                   relative_clock="hours since S5 onset", denominator="per-cell full measured library",
                   endpoint="log1p(CP10k) on unique gene symbol matches",
                   exposure="previous project diagnostics", scoring="same biological line, batch-equal")
    (out / "hues8_receipt.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "genes", "formal", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.genes, args.formal, args.out)
