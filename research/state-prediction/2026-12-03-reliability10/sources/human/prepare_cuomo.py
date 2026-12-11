"""Aggregate Cuomo author-reported expression counts by physical sorting plate."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def digest(path, algorithm):
    value = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def donor_components(cultures, donor_sets):
    """Connected experiments sharing observed donor identities must stay together."""
    connected = {c: {c} for c in cultures}
    for a in cultures:
        for b in cultures:
            if donor_sets[a] & donor_sets[b]:
                union = connected[a] | connected[b]
                for member in union:
                    connected[member] = union
    return {c: "+".join(sorted(connected[c])) for c in cultures}


def prepare(source, out, all_times=False):
    out.mkdir(parents=True, exist_ok=True)
    archive = source / "raw_counts.csv.zip"
    metadata = source / "cell_metadata_cols.tsv"
    if digest(archive, "md5") != "86044a350cc08ec7c0ad4068206bda0e":
        raise ValueError("Count archive differs from the Zenodo record.")
    if digest(metadata, "md5") != "c2e1fd0b1b268047bdcbdbb2f6dab0cb":
        raise ValueError("Cell metadata differs from the Zenodo record.")
    meta = pd.read_csv(metadata, sep="\t", index_col=0)
    assert meta.index.is_unique and (meta.index == meta.cell_name).all()
    assert (meta.well_type == "single cell").all() and meta.plate_well_id.is_unique
    nplates = meta.groupby(["experiment", "donor_short_id", "day"]).plate_id.nunique().unstack()
    times = np.array([0, 24, 48, 72] if all_times else [0, 24, 48])
    hours = {f"day{h // 24}": h for h in times}
    included = nplates.index if all_times else nplates[
        (nplates.day0 >= 1) & (nplates.day1 >= 2) & (nplates.day2 >= 1)
    ].index
    use = meta.day.isin(hours) & pd.MultiIndex.from_frame(
        meta[["experiment", "donor_short_id"]]
    ).isin(included)
    samples = meta.loc[use, ["experiment", "donor", "donor_short_id", "day", "plate_id", "plate_well_id"]].copy()
    samples["hours"] = samples.day.map(hours)
    keys = ["experiment", "donor_short_id", "hours", "plate_id"]
    bins = samples.groupby(keys, sort=True).ngroup()
    units = samples.groupby(keys, sort=True).size().rename("cells").reset_index()
    units["unit"] = np.arange(len(units))
    samples["unit"] = bins
    genes, counts = [], []
    with ZipFile(archive) as packed, packed.open("raw_counts.csv") as stream:
        cell_ids = next(csv.reader([stream.readline().decode()]))[1:]
        assert len(set(cell_ids)) == len(cell_ids) and set(cell_ids) == set(meta.index)
        codes = bins.reindex(cell_ids, fill_value=len(units)).to_numpy()
        for line in stream:
            label, values = line.rstrip().split(b",", 1)
            gene = label.strip(b'"').decode()
            gene_id = gene.split("_", 1)[0]
            if not gene_id.startswith("ENSG"):
                continue
            row = np.fromstring(values, sep=",", dtype=np.float64)
            assert len(row) == len(codes) and np.isfinite(row).all() and row.min() >= 0
            genes.append(gene_id)
            counts.append(np.bincount(codes, weights=row, minlength=len(units) + 1)[:-1])
    assert len(set(genes)) == len(genes)
    counts = np.stack(counts, axis=1)
    totals = counts.sum(axis=1)
    assert np.all(totals > 0)
    values = np.log1p(counts * (1e6 / totals[:, None])).astype(np.float32)
    trajectories = list(included)
    row_ids = {key: i for i, key in enumerate(trajectories)}
    reps = np.full((len(trajectories), len(times), 2, len(genes)), np.nan, dtype=np.float32)
    plate_ids = np.full(reps.shape[:3], "", dtype="U20")
    ncells = np.zeros(reps.shape[:3], dtype=int)
    for key, group in units.groupby(keys[:3], sort=True):
        experiment, line, hour = key
        i = row_ids[(experiment, line)]
        j = list(times).index(hour)
        for k, sample in enumerate(group.sort_values("plate_id").itertuples()):
            reps[i, j, k] = values[sample.unit]
            plate_ids[i, j, k] = str(sample.plate_id)
            ncells[i, j, k] = sample.cells
    cultures = sorted({e for e, _ in trajectories})
    # Include all donors observed anywhere in those culture experiments in the overlap graph.
    donor_sets = meta[meta.experiment.isin(cultures)].groupby("experiment").donor.agg(set)
    component = donor_components(cultures, donor_sets)
    components = np.array([component[e] for e, _ in trajectories])
    cultures_arr = np.array([e for e, _ in trajectories])
    donor_ids = np.array([line.split("_")[0] for _, line in trajectories])
    stem = "cuomo-all" if all_times else "cuomo"
    panel = out / f"{stem}-plates.npz"
    present = ncells > 0
    x = np.full((*reps.shape[:2], len(genes)), np.nan, dtype=np.float32)
    np.divide(np.nansum(reps, axis=2), present.sum(axis=2)[..., None], out=x,
              where=present.any(axis=2)[..., None])
    np.savez_compressed(panel, x=x, rep=reps, groups=components,
                        ids=np.array(["/".join(key) for key in trajectories]),
                        genes=np.array(genes), times=times, culture_ids=cultures_arr,
                        donor_ids=donor_ids, plate_ids=plate_ids, cells_per_plate=ncells,
                        replicate_type="physical Smart-seq2 sorting/library plate; same culture")
    samples.to_csv(out / f"{stem}-cell-map.tsv.gz", sep="\t", index_label="cell_id")
    units["summed_expression_counts"] = totals
    units.to_csv(out / f"{stem}-plates.tsv", sep="\t", index=False)
    with np.load(panel, allow_pickle=False) as data:
        assert len(np.unique(data["ids"])) == len(trajectories)
        if not all_times:
            assert np.isfinite(data["rep"][:, 1]).all() and np.isfinite(data["x"]).all()
        np.testing.assert_array_equal(np.isfinite(data["x"]).all(axis=-1), present.any(axis=-1))
        np.testing.assert_array_equal(np.isfinite(data["rep"]).all(axis=-1), present)
        np.testing.assert_array_equal(data["x"][present.any(axis=-1)],
                                      np.nanmean(reps[present.any(axis=-1)], axis=1))
    receipt = dict(source="https://zenodo.org/records/3625024",
                   design="https://doi.org/10.1038/s41467-020-14457-z",
                   sha256_inputs={p.name: digest(p, "sha256") for p in (archive, metadata)},
                   sha256_panel=digest(panel, "sha256"), archive_bytes=archive.stat().st_size,
                   cells_after_author_QC=len(meta), selected_cells=len(samples), genes=len(genes),
                   cultures=len(cultures), experiments_with_shared_donors=component,
                   independent_components=len(set(components)), donors=len(set(donor_ids)),
                   trajectories=len(trajectories), plate_by_line_measurements=len(units),
                   physical_plates=int(units.plate_id.nunique()),
                   min_cells_24h=int(ncells[:, 1][present[:, 1]].min()), max_cells_24h=int(ncells[:, 1].max()))
    (out / f"{stem}-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--all-times", action="store_true", help="All recorded trajectories at D0–D3, keeping missing plates and stages.")
    args = parser.parse_args()
    prepare(args.source, args.output, args.all_times)
