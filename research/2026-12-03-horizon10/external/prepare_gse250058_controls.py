"""Build the 21-day untreated-rat panel from individual GSE250058 counts."""

import argparse
import csv
import gzip
import re
from collections import Counter
from pathlib import Path

import numpy as np


def control_samples(soft_path):
    with gzip.open(soft_path, "rt", encoding="utf-8") as handle:
        blocks = handle.read().split("^SAMPLE = ")[1:]

    animals = ["1M", "2M", "3M", "4F", "5F", "6F"]
    sample_ids = {}
    for block in blocks:
        if "!Sample_characteristics_ch1 = tissue: whole blood\n" not in block:
            continue
        treatment = re.search(r"^!Sample_characteristics_ch1 = treatment: (.+)$", block, re.M)
        control = re.fullmatch(r"No Drug Usage, Day (\d+), Repeat (\d+)", treatment[1])
        if control is None:
            continue
        day, repeat = map(int, control.groups())
        sample_id = block.splitlines()[0]
        title = re.search(r"^!Sample_title = (.+)$", block, re.M)[1]
        token = re.search(r"R\d+LR\d+[-_]?(\d[MF]|[MF]\d)([^\]]*)\]$", title)
        animal = {"F6": "6F"}.get(token[1], token[1])
        index = animals.index(animal)
        sex = re.search(r"^!Sample_characteristics_ch1 = Sex: (.+)$", block, re.M)[1]
        if (sex, repeat) != ("male" if index < 3 else "female", index % 3 + 1):
            raise ValueError(f"Sex and repeat mismatch for rat {animal} in {sample_id}")
        if day > 1 and token[2] != f"-8-{day + 6}":
            raise ValueError(f"Date and sampling day mismatch for {sample_id}")
        if (animal, day) in sample_ids:
            raise ValueError(f"More than one sample for rat {animal} on day {day}")
        sample_ids[animal, day] = sample_id

    ids = np.array([[sample_ids[animal, day] for day in range(1, 22)] for animal in animals])
    if len(sample_ids) != ids.size or len(set(ids.flat)) != ids.size:
        raise ValueError("Expected 126 unique samples for six 21-day rat trajectories")
    groups = np.array([f"GSE250058_{animal}" for animal in animals])
    return groups, ids


def count_genes(path):
    counts = Counter()
    transcripts = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            transcript = row["transcript_id"]
            gene = row["Gene_Name"]
            count = int(row["counts"])
            if transcript in transcripts or not gene or count < 0:
                raise ValueError(f"Invalid transcript row in {path}")
            transcripts.add(transcript)
            counts[gene] += count
    return counts


def build(data_dir):
    groups, sample_ids = control_samples(data_dir / "GSE250058_family.soft.gz")
    counts = [count_genes(data_dir / "rat" / f"{sample_id}.csv.gz") for sample_id in sample_ids.flat]
    genes = sorted(set().union(*counts))
    values = np.array([[sample[gene] for gene in genes] for sample in counts], dtype=np.float64)
    sizes = values.sum(axis=1, keepdims=True)
    if np.any(sizes <= 0):
        raise ValueError("Empty count library")
    x = np.log1p(values / sizes * 1e6).astype(np.float32).reshape(*sample_ids.shape, len(genes))
    output = data_dir / "gse250058_control_24h.npz"
    np.savez_compressed(
        output, x=x, ids=groups, groups=groups, genes=genes, times=np.arange(21) * 24,
        sample_ids=sample_ids,
    )
    print(f"{output} {x.shape}, {len(groups)} independent animals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    build(parser.parse_args().data_dir)
