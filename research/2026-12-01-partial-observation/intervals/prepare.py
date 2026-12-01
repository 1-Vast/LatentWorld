"""Summarize observed RNA per donor, experiment and day, retaining incomplete histories."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent


def prepare(raw):
    cells, groups, graph = [], defaultdict(list), defaultdict(set)
    with (raw / "cell_metadata_cols.tsv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        names = next(reader)
        cols = [1 + names.index(k) for k in ("cell_name", "donor", "experiment", "plate_id", "sample_id", "day")]
        for i, row in enumerate(reader):
            cell, donor, experiment, plate, sample, day = [row[j] for j in cols]
            assert row[0] == cell
            cells.append(cell)
            groups[donor, experiment, day].append(i)
            for relation in (("e", experiment), ("p", plate), ("s", sample)):
                graph["d", donor].add(relation)
                graph[relation].add(("d", donor))
    component = {}
    for node in graph:
        if node in component:
            continue
        search, seen = [node], set()
        while search:
            head = search.pop()
            if head not in seen:
                seen.add(head)
                search.extend(graph[head] - seen)
        name = min(value for kind, value in seen if kind == "e")
        component.update(dict.fromkeys(seen, name))
    genes, features = [], []
    with ZipFile(raw / "log_normalised_counts.csv.zip") as zipfile:
        with zipfile.open("log_normalised_counts.csv") as stream:
            assert next(csv.reader([stream.readline().decode()]))[1:] == cells
            for _ in range(16):
                name, values = stream.readline().split(b",", 1)
                genes.append(name.decode().strip('"'))
                features.append(np.fromstring(values.decode(), sep=",", dtype=np.float32))
    x = np.stack(features, axis=1) * np.float32(np.log(2))
    pairs = sorted({(d, e) for d, e, day in groups if day in ("day0", "day1", "day2")})
    counts = np.zeros((len(pairs), 3), dtype=int)
    mean = np.full((len(pairs), 3, len(genes)), np.nan)
    for i, (donor, experiment) in enumerate(pairs):
        for day in range(3):
            idx = groups[donor, experiment, f"day{day}"]
            counts[i, day] = len(idx)
            if idx:
                mean[i, day] = x[idx].mean(0, dtype=float)
    return dict(mean=mean, counts=counts, donor=np.array([d for d, e in pairs]),
                unit=np.array([component["d", d] for d, e in pairs]), gene=np.array(genes))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--raw", type=Path, default=HERE.parents[2]/"datatset/Cuomo 2020")
    args = cli.parse_args()
    arrays = prepare(args.raw)
    np.savez_compressed(HERE/"cuomo.npz", **arrays)
    receipt = {}
    for name in ("cell_metadata_cols.tsv", "log_normalised_counts.csv.zip"):
        with (args.raw/name).open("rb") as f:
            receipt[name] = hashlib.file_digest(f, "sha256").hexdigest()
    (HERE/"source.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
