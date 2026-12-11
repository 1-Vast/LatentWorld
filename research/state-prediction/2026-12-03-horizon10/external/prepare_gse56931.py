"""Build the 08:00 four-day panel from the GSE56931 series matrix."""

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np


def annotated_probes(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle, delimiter="\t")
        header = next(row for row in rows if row and row[0] == "ID")
        symbol_column = header.index("Gene symbol")
        gene_id_column = header.index("Gene ID")
        return {
            row[0]: row[symbol_column]
            for row in rows
            if len(row) == len(header)
            and row[gene_id_column].isdigit()
            and row[symbol_column]
            and "///" not in row[symbol_column]
        }


def build(matrix_path, annotation_path, output):
    probe_symbols = annotated_probes(annotation_path)
    times = np.array([0, 24, 48, 72])
    metadata = {}
    with gzip.open(matrix_path, "rt", encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle, delimiter="\t")
        for row in rows:
            if not row:
                continue
            if row[0] == "!Sample_characteristics_ch1":
                key = row[1].split(": ", 1)[0]
                metadata[key] = [cell.split(": ", 1)[1] for cell in row[1:]]
            if row[0] == "!Sample_geo_accession":
                accessions = row[1:]
            if row[0] == "ID_REF":
                if accessions != row[1:] or len(set(accessions)) != len(accessions):
                    raise ValueError("Series matrix columns do not match unique GSM IDs")
                break

        positions = {}
        for index, (person, day, hour) in enumerate(
            zip(metadata["patient"], metadata["day"], metadata["hour"], strict=True)
        ):
            key = person, (int(day) - 1) * 24 + int(hour) - 8
            if key in positions:
                raise ValueError(f"Duplicate participant and time {key}")
            positions[key] = index
        people = sorted(set(metadata["patient"]))
        if len(people) != 14 or len(positions) != 249:
            raise ValueError("Unexpected participant or sample count")
        selected = np.array([[positions[person, time] for time in times] for person in people])
        sample_ids = np.array(accessions)[selected]
        conditions = np.array(metadata["biological group"])[selected]
        if not np.all(conditions == ["baseline", "baseline", "sleep deprivation", "recovery"]):
            raise ValueError("Unexpected submitted labels for the 08:00 blood draws")

        values = defaultdict(list)
        for row in rows:
            if not row or row[0] == "!series_matrix_table_end":
                continue
            if len(row) != len(accessions) + 1:
                raise ValueError(f"Unexpected matrix row width for {row[0]}")
            gene = probe_symbols.get(row[0])
            if gene:
                values[gene].append(np.array(row[1:])[selected].astype(np.float32))

    genes = sorted(values)
    x = np.stack([np.mean(values[gene], axis=0) for gene in genes], axis=-1)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite values in selected series matrix samples")
    groups = np.array([f"GSE56931_{person}" for person in people])
    np.savez_compressed(
        output, x=x, groups=groups, ids=groups, genes=genes, times=times,
        sample_ids=sample_ids,
    )
    print(f"{output} {x.shape}, {len(groups)} independent participants")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()
    build(
        args.data_dir / "GSE56931_series_matrix.txt.gz",
        args.data_dir / "GPL10379.annot.gz",
        args.data_dir / "gse56931_24h.npz",
    )
