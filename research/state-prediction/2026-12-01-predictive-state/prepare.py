"""Prepare the public Cuomo panel using original cell identifiers and group isolation."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[1] / "datatset" / "Cuomo 2020"


def prepare(directory):
    metadata = directory / "cell_metadata_cols.tsv"
    archive = directory / "log_normalised_counts.csv.zip"
    cells, groups, graph = [], defaultdict(list), defaultdict(set)
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader)
        cols = [1 + header.index(k) for k in ("cell_name", "donor", "experiment", "plate_id", "sample_id", "day")]
        for i, row in enumerate(reader):
            cell, donor, experiment, plate, sample, day = (row[col] for col in cols)
            assert cell == row[0]
            cells.append(cell)
            groups[donor, experiment, day].append(i)
            for node in (("experiment", experiment), ("plate", plate), ("sample", sample)):
                graph["donor", donor].add(node)
                graph[node].add(("donor", donor))
    components = {}
    for node in sorted(graph):
        if node in components:
            continue
        pending, reached = [node], set()
        while pending:
            cur = pending.pop()
            if cur not in reached:
                reached.add(cur)
                pending.extend(graph[cur] - reached)
        name = min(x[1] for x in reached if x[0] == "experiment")
        components.update(dict.fromkeys(reached, name))
    pairs = sorted((d, e) for (d, e, t), group in groups.items()
                   if t == "day2" and min(len(group), len(groups.get((d, e, "day3"), []))) >= 10)
    size = Counter(components["donor", d] for d, _ in pairs)
    train, *others = sorted(size, key=lambda k: (-size[k], k))
    validation = sorted(others)[0]
    with ZipFile(archive) as z, z.open("log_normalised_counts.csv") as expression:
        assert next(csv.reader([expression.readline().decode()]))[1:] == cells
        panel, features = [], []
        for _ in range(16):
            name, values = expression.readline().split(b",", 1)
            features.append(name.decode().strip('"'))
            panel.append(np.fromstring(values.decode(), sep=",", dtype=np.float32))
    matrix = np.stack(panel, axis=1) * np.float32(np.log(2))
    assert matrix.shape == (len(cells), 16) and np.isfinite(matrix).all()
    rng = np.random.default_rng(832)
    draws, means, stds, labels, blocks, environments, counts = [], [], [], [], [], [], []
    for d, e in pairs:
        idx = [groups[d, e, f"day{day}"] for day in range(3)]
        if min(map(len, idx)) < 16:
            continue
        unit = components["donor", d]
        labels.append("train" if unit == train else "validation" if unit == validation else "test")
        blocks.append(unit)
        environments.append(e)
        counts.append(list(map(len, idx)))
        draws.append([matrix[rng.choice(ix, 16, replace=False)] for ix in idx])
        means.append([matrix[ix].mean(0, dtype=np.float64) for ix in idx])
        stds.append([matrix[ix].std(0, dtype=np.float64) for ix in idx])
    np.savez_compressed(HERE / "panel.npz", draws=draws, means=means, stds=stds, labels=labels,
                        unit=blocks, experiment=environments, counts=counts)
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {"features": features, "n_pairs": dict(Counter(labels)), "units": sorted(set(blocks)),
               "inputs": {p.name: digest(p) for p in (metadata, archive)}}
    (HERE / "panel.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(receipt["n_pairs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--directory", type=Path, default=DEFAULT)
    prepare(cli.parse_args().directory)
