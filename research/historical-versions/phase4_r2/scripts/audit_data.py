"""Read local data identities, metadata, and a bounded expression sample."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import io
from itertools import combinations, islice
import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np


def decode(values):
    values = np.asarray(values)
    return values.astype(str) if values.dtype.kind in "OSU" else values


def column(field):
    if isinstance(field, h5py.Dataset):
        return decode(field[:])
    categories = decode(field["categories"][:])
    codes = field["codes"][:]
    return np.asarray([categories[code] if code >= 0 else "<missing>" for code in codes])


def matrix_header(matrix):
    data = matrix["data"]
    sample = data[:min(65536, len(data))]
    return {
        "shape": matrix.attrs.get("shape", matrix.attrs.get("h5sparse_shape")).tolist(),
        "encoding": str(matrix.attrs.get("encoding-type", matrix.attrs.get("h5sparse_format", "unspecified"))),
        "dtype": str(data.dtype),
        "nnz": len(data),
        "sample_nonfinite": int((~np.isfinite(sample)).sum()),
        "sample_negative": int((sample < 0).sum()),
        "sample_fractional": int((sample != np.trunc(sample)).sum()),
        "sample_size": len(sample),
    }


def identity(values):
    return {"rows": len(values), "unique": len(set(values)), "duplicate_rows": len(values) - len(set(values))}


def match(left, right):
    return {
        "left_only": len(set(left) - set(right)),
        "right_only": len(set(right) - set(left)),
        "position_mismatches": sum(a != b for a, b in zip(left, right)) + abs(len(left) - len(right)),
        "order_equal": list(left) == list(right),
    }


def support(rows, phases):
    counts = Counter(tuple(row) for row in rows)
    groups = defaultdict(set)
    for row in counts:
        groups[row[:-1]].add(row[-1])
    pair_coverage = {}
    for start, end in combinations(phases, 2):
        n_supported = sum({start, end} <= observed for observed in groups.values())
        pair_coverage[f"{start}->{end}"] = {"supported": n_supported, "unsupported": len(groups) - n_supported}
    return {
        "groups": len(groups),
        "pair_coverage": pair_coverage,
        "cell_counts": [[*group, count] for group, count in sorted(counts.items())],
    }


def cuomo(root):
    with (root / "cell_metadata_cols.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        columns = next(reader)
        metadata = list(reader)
    widths = Counter(map(len, metadata))
    if set(widths) != {len(columns) + 1}:
        raise ValueError(f"Unexpected Cuomo metadata row widths: {widths}")
    row_ids = [row[0] for row in metadata]
    fields = {key: [row[columns.index(key) + 1] for row in metadata]
              for key in ["cell_name", "donor", "experiment", "day"]}
    archives = {}
    for path in sorted(root.glob("*.csv.zip")):
        with ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"Unexpected CSV members in {path}")
            with archive.open(members[0]) as member:
                reader = csv.reader(io.TextIOWrapper(member, encoding="utf-8", newline=""))
                header = next(reader)[1:]
                rows = list(islice(reader, 3))
        sampled = np.asarray([row[1:] for row in rows], dtype=float)
        archives[path.name] = {
            "archive_members": members,
            "cell_axis": identity(header),
            "row_id_match": match(header, row_ids),
            "cell_name_match": match(header, fields["cell_name"]),
            "sample_gene_ids": [row[0] for row in rows],
            "sample_nonfinite": int((~np.isfinite(sampled)).sum()),
            "sample_fractional": int((sampled != np.trunc(sampled)).sum()),
        }
    stages = sorted(set(fields["day"]))
    return {
        "metadata_header_width": len(columns),
        "metadata_row_widths": widths,
        "row_id": identity(row_ids),
        "cell_name": identity(fields["cell_name"]),
        "metadata_id_match": match(row_ids, fields["cell_name"]),
        "stages": Counter(fields["day"]),
        "donors": len(set(fields["donor"])),
        "experiments": len(set(fields["experiment"])),
        "archives": archives,
        "donor_stage_support": support(zip(fields["donor"], fields["day"]), stages),
        "donor_experiment_stage_support": support(zip(fields["donor"], fields["experiment"], fields["day"]), stages),
    }


def jerber(path):
    with h5py.File(path, "r") as source:
        obs = source["obs"][:]
        fields = {}
        for key in ["donor_id", "pool_id", "sample_id", "sample_index", "time_point", "treatment"]:
            categories = decode(source[f"uns/{key}_categories"][:])
            fields[key] = np.asarray([categories[code] if code >= 0 else "<missing>" for code in obs[key]])
        matrix = matrix_header(source["X"])
        features = identity(decode(source["var"][:]["index"]))
    donors, pools, samples, times, treatment = [fields[key] for key in
        ["donor_id", "pool_id", "sample_id", "time_point", "treatment"]]
    edges = set(zip(donors, pools))
    graph = defaultdict(set)
    for donor, pool in edges:
        graph["donor", donor].add(("pool", pool))
        graph["pool", pool].add(("donor", donor))
    unassigned = set(graph)
    components = []
    stages = sorted(set(times), key=lambda stage: int(stage.removeprefix("D")))
    while unassigned:
        component = set()
        stack = [min(unassigned)]
        while stack:
            vertex = stack.pop()
            if vertex not in component:
                component.add(vertex)
                stack.extend(graph[vertex] - component)
        unassigned -= component
        component_donors = sorted(value for axis, value in component if axis == "donor")
        component_pools = sorted(value for axis, value in component if axis == "pool")
        mask = np.isin(donors, component_donors)
        components.append({
            "donors": component_donors,
            "pools": component_pools,
            "samples": sorted(set(samples[mask])),
            "stages": Counter(times[mask]),
            "cells": int(mask.sum()),
            "untreated_stage_support": support(zip(
                donors[mask & (treatment == "NONE")], pools[mask & (treatment == "NONE")],
                times[mask & (treatment == "NONE")]), stages),
        })
    components.sort(key=lambda component: component["pools"])
    all_donors = sorted(set(donors))
    all_pools = sorted(set(pools))
    rotations = {}
    partition_tests = {
        "strict_donor_pool": [np.isin(donors, component["donors"]) for component in components],
        "donor_only": [np.isin(donors, all_donors[index::3]) for index in range(3)],
        "pool_only": [np.isin(pools, all_pools[index::3]) for index in range(3)],
    }
    for split_name, test_masks in partition_tests.items():
        rotations[split_name] = []
        for mask in test_masks:
            eligible = mask & (treatment == "NONE")
            rotations[split_name].append({
                "test_donors": sorted(set(donors[mask])),
                "test_pools": sorted(set(pools[mask])),
                "shared_donors": len(set(donors[mask]) & set(donors[~mask])),
                "shared_pools": len(set(pools[mask]) & set(pools[~mask])),
                "shared_samples": len(set(samples[mask]) & set(samples[~mask])),
                "test_stages_untreated": Counter(times[eligible]),
                "test_untreated_groups": support(zip(donors[eligible], pools[eligible], times[eligible]), stages),
            })
    return {
        "matrix": matrix,
        "features": features,
        "cell_axis": identity(decode(obs["index"])),
        "donors": len(all_donors),
        "pools": len(all_pools),
        "samples": len(set(samples)),
        "sample_indices": len(set(fields["sample_index"])),
        "donor_pool_edges": len(edges),
        "stages": Counter(times),
        "treatment_metadata": Counter(treatment),
        "components": components,
        "rotations": rotations,
    }


def tabula(path):
    with h5py.File(path, "r") as source:
        obs = source["obs"]
        primary = column(obs["is_primary_data"]).astype(bool)
        donors = column(obs["donor_id"])
        samples = column(obs["sample_id"])
        var = source["var"]
        raw_var = source["raw/var"]
        fields = [column(obs[key]) for key in ["assay", "tissue", "_scvi_batch"]]
        donor_samples = sorted(set(zip(donors[primary], samples[primary])))
        sample_donors = defaultdict(set)
        for donor, sample in donor_samples:
            sample_donors[sample].add(donor)
        ensembl_ids = column(var["ensembl_id"])
        return {
            "matrix": matrix_header(source["X"]),
            "raw_matrix": matrix_header(source["raw/X"]),
            "primary_cells": int(primary.sum()),
            "donors_all": Counter(donors),
            "donors_primary": Counter(donors[primary]),
            "sample_labels_all": len(set(samples)),
            "sample_labels_primary": len(sample_donors),
            "primary_donor_sample_keys": len(donor_samples),
            "primary_sample_labels_shared_across_donors": sorted(
                label for label, owners in sample_donors.items() if len(owners) > 1),
            "assays_primary": Counter(fields[0][primary]),
            "tissues_primary": Counter(fields[1][primary]),
            "batches_primary": Counter(fields[2][primary]),
            "ensembl_id": identity(ensembl_ids),
            "ensembl_id_ensg_prefix": sum(value.startswith("ENSG") for value in ensembl_ids),
            "var_axis": identity(column(var["_index"])),
            "raw_var_axis": identity(column(raw_var["_index"])),
            "raw_X_var_match": match(column(raw_var["_index"]), column(var["_index"])),
        }


def spatial(corpus, xenium):
    with h5py.File(xenium / "cell_feature_matrix.h5", "r") as source:
        barcodes = decode(source["matrix/barcodes"][:])
        raw_shape = source["matrix/shape"][:].tolist()
        raw_features = decode(source["matrix/features/id"][:])
        feature_types = decode(source["matrix/features/feature_type"][:])
        raw_genes = set(raw_features[feature_types == "Gene Expression"])
    with gzip.open(xenium / "cells.csv.gz", "rt", newline="") as stream:
        raw_rows = list(csv.DictReader(stream))
    raw_ids = [row["cell_id"] for row in raw_rows]
    raw_centers = {row["cell_id"]: (float(row["x_centroid"]), float(row["y_centroid"])) for row in raw_rows}
    records = {}
    file_units = {}
    for path in sorted(corpus.glob("*.h5ad")):
        with h5py.File(path, "r") as source:
            obs = source["obs"]
            ids = column(obs[obs.attrs["_index"]])
            donors = column(obs["donor_id"])
            libraries = column(obs["library_key"])
            x, y, xc, yc = [column(obs[key]) for key in ("x", "y", "x_centroid", "y_centroid")]
            feature_ids = column(source["var/_index"])
            file_units[path.name] = (set(ids), set(zip(donors, libraries, ids)))
            rows = {
                "matrix": matrix_header(source["X"]),
                "cell_axis": identity(ids),
                "obsm": list(source["obsm"]),
                "section_candidate_fields": sorted(key for key in obs if "section" in key or "region" in key),
                "tissues": Counter(column(obs["tissue"])),
                "feature_axis": identity(feature_ids),
                "feature_ids": feature_ids.tolist(),
                "features_shared_with_raw_xenium_gene_expression": len(set(feature_ids) & raw_genes),
                "finite_xy_pairs": int((np.isfinite(x) & np.isfinite(y)).sum()),
                "finite_centroid_pairs": int((np.isfinite(xc) & np.isfinite(yc)).sum()),
                "identical_xy_centroid_rows": int(((x == xc) & (y == yc)).sum()),
                "donor_library_counts": [[*key, count] for key, count in sorted(Counter(zip(donors, libraries)).items())],
            }
        matching = [(barcode, library, x_coord, y_coord) for barcode, library, x_coord, y_coord
                    in zip(ids, libraries, xc, yc) if barcode in raw_centers]
        rows["raw_coordinate_join_same_barcode_rows"] = len(matching)
        rows["raw_coordinate_join_within_0_001"] = Counter(
            library for barcode, library, x_coord, y_coord in matching
            if max(abs(x_coord - raw_centers[barcode][0]), abs(y_coord - raw_centers[barcode][1])) <= 0.001)
        records[path.name] = rows
    return {
        "raw_matrix_shape_feature_by_cell": raw_shape,
        "raw_barcodes": identity(barcodes),
        "raw_cell_csv_axis": identity(raw_ids),
        "raw_barcode_cell_csv_match": match(barcodes, raw_ids),
        "raw_feature_types": Counter(feature_types),
        "raw_gene_expression_ids": sorted(raw_genes),
        "corpus_cross_file_identity": {
            f"{left} / {right}": {
                "barcode_overlap": len(file_units[left][0] & file_units[right][0]),
                "donor_library_barcode_overlap": len(file_units[left][1] & file_units[right][1]),
            }
            for left, right in combinations(file_units, 2)
        },
        "corpora": records,
    }


def parse_metadata(root):
    records = {}
    sets = {}
    for path in sorted(root.glob("*.h5ad")):
        with h5py.File(path, "r") as source:
            obs = source["obs"]
            fields = {key: column(obs[key]) for key in ("_index", "donor", "sample", "cell_type", "treatment", "cytokine")}
            matrix = source["X"]
            records[path.name] = {
                "shape": matrix.attrs["shape"].tolist(),
                "encoding": matrix.attrs["encoding-type"],
                "observed_labels": {key: len(set(values)) for key, values in fields.items()},
            }
            sets[path.name] = {
                **{key: set(values) for key, values in fields.items()},
                "donor_sample": set(zip(fields["donor"], fields["sample"])),
            }
    first, second = sorted(sets)
    return {"files": records, "shared_labels": {key: len(sets[first][key] & sets[second][key]) for key in sets[first]}}


def optional_assets(root):
    with h5py.File(next((root / "cHSPCTrack").glob("*.h5ad")), "r") as source:
        chspc = {
            "matrix": matrix_header(source["X"]),
            "layers": list(source["layers"]),
            "time_fields": [name for name in source["obs"] if "day" in name],
            "experiment_fields": [name for name in source["obs"] if name.startswith("exp_id_")],
            "lineage_fields": [name for name in source["obs"] if "clon" in name.lower() or "lineage" in name.lower()],
        }
    with gzip.open(next((root / "BMMC CITE-seq").glob("*.h5ad.gz")), "rb") as stream:
        bmmc_signature = stream.read(8).hex()
    return {"chspc": chspc, "bmmc_decompressed_signature": bmmc_signature}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset_root
    result = {
        "dataset_root": str(root.resolve()),
        "cuomo": cuomo(root / "Cuomo 2020"),
        "jerber": jerber(next((root / "Jerber 2021").glob("*.h5"))),
        "tabula": tabula(next(root.glob("CELL*/*.h5ad"))),
        "spatial": spatial(root / "SpatialCorpus-110M", root / "Xenium Human Brain"),
        "parse_metadata_only": parse_metadata(root / "Human Cytokine Dictionary"),
        "optional_assets": optional_assets(root),
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
