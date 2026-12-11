"""Prepare complete eight-day population trajectories from the Strober count table."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def prepare(source, output):
    with gzip.open(source, "rt") as stream:
        header = next(stream).split()
        labels = [column.rsplit("_", 1) for column in header[1:]]
        positions = {(person, int(day)): i for i, (person, day) in enumerate(labels)}
        assert len(positions) == len(labels) and header[0] == "Gene_id"
        records = [line.split() for line in stream if line.strip()]
    genes = np.array([row[0] for row in records])
    counts = np.array([row[1:] for row in records], dtype=float)
    assert counts.shape == (len(genes), len(labels)) and np.isfinite(counts).all()
    assert len(np.unique(genes)) == len(genes) and counts.min() >= 0
    totals = counts.sum(axis=0)
    assert totals.min() > 0
    log_cpm = np.log1p(1e6 * counts / totals)
    people = sorted({person for person, _ in positions})
    days = range(8)
    kept = [person for person in people if all((person, day) in positions for day in days)]
    idx = np.array([[positions[person, day] for day in days] for person in kept])
    groups = np.array(["GSE122380/" + person for person in kept])
    np.savez_compressed(output, x=log_cpm[:, idx].transpose(1, 2, 0).astype("float32"),
                        groups=groups, ids=groups, genes=genes, times=24 * np.arange(8))
    info = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "bytes": source.stat().st_size, "source_samples": len(labels),
            "source_features": len(genes), "people": len(people), "included": kept,
            "missing_first_eight": {p:[d for d in days if (p,d) not in positions] for p in people if p not in kept},
            "columns_used": [[header[j+1] for j in row] for row in idx]}
    output.with_suffix(".json").write_text(json.dumps(info,indent=2)+"\n")
    print(len(kept), counts.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    prepare(args.source, args.output)
