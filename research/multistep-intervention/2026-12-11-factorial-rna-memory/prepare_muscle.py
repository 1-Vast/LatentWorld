"""Build donor/leg-matched bulk muscle RNA panels from three GEO series in one cohort."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests


SERIES = ("GSE58608", "GSE60590", "GSE60833")
COMPLETE_LATE = [4, 5, 9, 12, 13, 16, 20, 26, 27]
COMPLETE_THREE = [4, 5, 12, 16, 20, 26, 27]
WHEN = {1: "pre-training period 1", 2: "post-training period 1",
        3: "pre-training period 2", 4: "post-training period 2"}
STABLE_ID = r"^(ENSG\d{11})(?:\.\d+)?$"


def fetch(path, url, size=None, tar=None):
    def validate(data):
        if size is not None and len(data) != size:
            raise ValueError(f"{path.name} has {len(data)} bytes, expected {size}")
        if path.suffix == ".gz":
            gzip.decompress(data)  # Check the source gzip CRC and length before caching.
        return data

    if path.is_file():
        return validate(path.read_bytes())
    if tar is not None and tar.is_file():
        with tarfile.open(tar) as archive:
            member, = [m for m in archive.getmembers() if Path(m.name).name == path.name]
            data = validate(archive.extractfile(member).read())
    else:
        for attempt in range(5):
            try:
                response = requests.get(url, timeout=(15, 90))
                response.raise_for_status()
                data = validate(response.content)
                break
            except (requests.RequestException, ValueError, OSError, EOFError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return data


def sources(raw):
    records, hashes = [], {}
    for gse in SERIES:
        base = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse[:-3]}nnn/{gse}"
        matrix = gse + "_series_matrix.txt.gz"
        data = fetch(raw / matrix, f"{base}/matrix/{matrix}")
        hashes[matrix] = hashlib.sha256(data).hexdigest()
        rows = defaultdict(list)
        for row in csv.reader(io.StringIO(gzip.decompress(data).decode()), delimiter="\t"):
            if row:
                rows[row[0]].append(row[1:])
        data = fetch(raw / (gse + "_filelist.txt"), base + "/suppl/filelist.txt")
        hashes[gse + "_filelist.txt"] = hashlib.sha256(data).hexdigest()
        sizes = {r["Name"]: int(r["Size"]) for r in csv.DictReader(
            io.StringIO(data.decode()), delimiter="\t") if r["#Archive/File"] == "File"}
        for i, gsm in enumerate(rows["!Sample_geo_accession"][0]):
            char = dict(v[i].split(": ", 1) for v in rows["!Sample_characteristics_ch1"])
            sample_id = char["original sample id"]
            m = re.fullmatch(r"(\d+)([TU])([1234])", sample_id)
            unit, arm, visit = m.groups()
            visit = int(visit)
            physical_leg = char["biopsy location"].removesuffix(" leg")
            if (char["tissue"] != "skeletal muscle" or physical_leg not in ("left", "right")
                    or char.get("time point", WHEN[visit]) != WHEN[visit]):
                raise ValueError((gsm, char))
            url = rows["!Sample_supplementary_file_1"][0][i].replace("ftp://", "https://", 1)
            filename = url.rsplit("/", 1)[1]
            if filename.lower() != f"{gsm}_{sample_id}.fpkm.txt.gz".lower():
                raise ValueError((gsm, sample_id, filename))
            records.append(dict(source=gse, gsm=gsm, sample_id=sample_id, unit=int(unit),
                                history=int(arm == "T"), physical_leg=physical_leg, sex=char["gender"],
                                visit=visit, stage=visit-2, suffix={3: 0, 4: 1}.get(visit, -1),
                                months_from_p1_end={1: -3, 2: 0, 3: 9, 4: 12}[visit],
                                filename=filename, url=url, bytes=sizes[filename]))
    frame = pd.DataFrame(records).sort_values(["unit", "visit", "history"]).reset_index(drop=True)
    if len(frame) != 125 or not frame.gsm.is_unique or not frame.sample_id.is_unique:
        raise ValueError("Deposited library count or sample identifiers changed")
    frame["selected"] = frame.unit.isin(COMPLETE_LATE)
    used = frame[frame.selected]
    if ((used.groupby(["unit", "history"]).physical_leg.nunique() != 1).any()
            or (used.groupby(["unit", "physical_leg"]).history.nunique() != 1).any()
            or (used.groupby("unit").sex.nunique() != 1).any()):
        raise ValueError("Physical leg or donor mapping changed across biopsies")
    late = frame[frame.visit >= 3].groupby("unit").size()
    all_three = frame[frame.visit >= 2].groupby("unit").size()
    if list(late[late == 4].index) != COMPLETE_LATE or list(all_three[all_three == 6].index) != COMPLETE_THREE:
        raise ValueError("Donor-level completeness differs from published metadata audit")
    return frame, hashes


def read_sample(row, raw):
    data = fetch(raw / row.filename, row.url, row.bytes, raw / (row.source + "_RAW.tar"))
    table = pd.read_csv(io.BytesIO(data), compression="gzip", sep="\t", keep_default_na=False,
                        usecols=["gene_id", "gene_short_name", "FPKM", "FPKM_status"])
    table["id"] = table["gene_id"].str.extract(STABLE_ID, expand=False)
    base = table.dropna(subset=["id"])
    unique = base.loc[~base.id.duplicated(keep=False)].set_index("id")
    value = pd.to_numeric(unique.FPKM, errors="coerce")
    valid = np.isfinite(value) & value.ge(0)
    return (value.where(valid).astype("float32"), unique.gene_short_name,
            hashlib.sha256(data).hexdigest(), unique.FPKM_status)


def main(raw, out, metadata_only):
    raw.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    frame, hashes = sources(raw)
    selected = frame[frame.selected].copy()
    counts = selected.visit.value_counts().to_dict()
    if counts != {1: 15, 2: 16, 3: 18, 4: 18}:
        raise ValueError(counts)
    frame.to_csv(out / "muscle_samples.tsv", sep="\t", index=False)
    info = dict(series_matrix_and_filelist_sha256=hashes, deposited=len(frame),
                second_period_libraries=int((frame.visit >= 3).sum()), selected_files=len(selected),
                selected_compressed_bytes=int(selected.bytes.sum()), visits=counts,
                complete_late=COMPLETE_LATE, complete_three=COMPLETE_THREE,
                late_partials={str(unit): list(g.sample_id) for unit, g in
                               frame[(frame.visit >= 3) & ~frame.selected].groupby("unit")},
                paper="https://doi.org/10.1371/journal.pgen.1006294",
                physical_unit="Human donor, one randomized initially trained leg T and contralateral leg U.",
                metadata_conflicts_outside_selected="Nonreturning donors 2 and 7 have contradictory GEO leg annotations in period 1. Their rows remain in the registry only.",
                suffix="Period 2 pre/post paired biopsy. Both legs retrained; no contemporaneous untrained leg.",
                times="P1 12 weeks, 9 months recovery, P2 12 weeks. Month coordinates are scheduled approximations.",
                expression="Natural log1p of all nonnegative finite author Cufflinks FPKM, including LOWDATA. Nonunique, absent or invalid are NaN. ok marks finite FPKM with source status OK.",
                axis="Unique stable Ensembl gene IDs on the 4T1 pre-P1 source file, sorted by ID; no expression cutoff. Other libraries aligned by ID, without post-treatment intersection.")
    receipt = out / "muscle_source.json"
    receipt.write_text(json.dumps(info, indent=2) + "\n")
    if metadata_only:
        return
    with ThreadPoolExecutor(max_workers=4) as workers:
        values = list(workers.map(lambda row: read_sample(row, raw), selected.itertuples(index=False)))
    baseline = values[list(selected.sample_id).index("4T1")][1].sort_index()
    axis = baseline.index
    raw_y = np.stack([v[0].reindex(axis).to_numpy() for v in values])
    status_names = ["ABSENT_OR_NONUNIQUE"] + sorted({key for v in values for key in v[3].unique()})
    statuses = np.stack([pd.Categorical(v[3].reindex(axis).fillna(status_names[0]),
                         categories=status_names).codes for v in values])
    info["gene_count"] = len(axis)
    info["files"] = {row.gsm: dict(sha256=v[2], status_counts=v[3].value_counts().to_dict(),
                                    same_unique_id_set_as_4T1=v[1].index.sort_values().equals(axis),
                                    missing_on_axis=int(np.isnan(raw_y[j]).sum()))
                     for j, (row, v) in enumerate(zip(selected.itertuples(index=False), values))}
    for name, mask in (("muscle", selected.visit >= 3), ("muscle_trajectory", selected.visit >= 2),
                       ("muscle_initial", selected.visit == 1)):
        rows = selected[mask]
        fpkm = raw_y[mask.to_numpy()]
        status = statuses[mask.to_numpy()]
        arrays = {k: rows[k].to_numpy(dtype=str) for k in
                  ("unit", "gsm", "source", "sample_id", "sex", "physical_leg")}
        arrays.update({k: rows[k].to_numpy(dtype=int) for k in
                       ("history", "suffix", "stage", "visit", "months_from_p1_end")})
        np.savez_compressed(out / (name + ".npz"), **arrays, gene=axis.to_numpy(dtype=str),
                            gene_symbol=baseline.to_numpy(dtype=str), expression=np.log1p(fpkm),
                            fpkm=fpkm, observed=np.isfinite(fpkm),
                            status=status, status_names=np.array(status_names),
                            ok=np.isfinite(fpkm) & (status == status_names.index("OK")))
    receipt.write_text(json.dumps(info, indent=2) + "\n")
    print(f"{out}: 9 paired late donors, 7 complete three-stage donors, {len(axis)} genes", flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--raw", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--metadata-only", action="store_true")
    cfg = args.parse_args()
    main(cfg.raw, cfg.out, cfg.metadata_only)
