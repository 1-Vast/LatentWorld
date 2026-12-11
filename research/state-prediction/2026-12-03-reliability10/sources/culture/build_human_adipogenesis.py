"""Build the pre-specified human adipogenic study panel from GEO processed samples."""
import csv
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(os.environ.get("LCW_CULTURE_DATA", "data/culture"))
OUT = Path(__file__).resolve().parent
GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc="
STUDIES = {
    "GSE20697": ("GPL570", "human adipose stromal cell", "technical hybridization", [2, 1, 2]),
    "GSE80614": ("GPL6947", "human marrow MSC", "parallel RNA isolates of pooled culture wells", [3, 3, 3]),
    "GSE84500": ("GPL570", "human marrow MSC", "biological culture replicates; donor-to-array assignments unreported", [6, 3, 3]),
    "GSE249195": ("RNAseq", "human subcutaneous preadipocyte", "separate isogenic wells", [4, 4, 4]),
}
TIMES = [0, 24, 48]


def read_samples(study):
    matrix_file = DATA / f"{study}_series_matrix.txt.gz"
    fields = {}
    with gzip.open(matrix_file, "rt", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row:
                continue
            if row[0] == "!series_matrix_table_begin":
                break
            if row[0] in ("!Sample_geo_accession", "!Sample_title", "!Sample_source_name_ch1"):
                fields[row[0]] = row[1:]
    samples = []
    for gsm, title, source in zip(fields["!Sample_geo_accession"], fields["!Sample_title"], fields["!Sample_source_name_ch1"], strict=True):
        column = gsm
        if study == "GSE20697":
            match = re.fullmatch(r"hASC pre-adipocyte, day ([012])", source)
            if not match:
                continue
            hour = int(match[1]) * 24
            replicate = int(title.rsplit("rep", 1)[1])
        elif study == "GSE80614":
            match = re.fullmatch(r"AD_(0hr|1d|2d)-(\d+)", title)
            if not match:
                continue
            hour = {"0hr": 0, "1d": 24, "2d": 48}[match[1]]
            replicate = int(match[2])
        elif study == "GSE84500":
            match = re.fullmatch(r"hMSC_T([012])_(Ctrl|bmp\+ibmx)_rep(\d+)", title)
            if not match:
                continue
            assert (match[1] == "0") == (match[2] == "Ctrl")
            hour, replicate = 24 * int(match[1]), int(match[3])
        else:
            match = re.fullmatch(r"Sample 1, Day ([012]), replicate (\d+)", title)
            if not match:
                continue
            hour, replicate = 24 * int(match[1]), int(match[2])
            column = f"S1_D{match[1]}_R{replicate}"
        samples.append(dict(study=study, gsm=gsm, title=title, source=source, column=column, hour=hour, replicate=replicate,
                            cell_source=STUDIES[study][1], replicate_type=STUDIES[study][2], url=GEO+gsm))
    return pd.DataFrame(samples).sort_values(["hour","replicate"])


def load_native(study, meta):
    platform = STUDIES[study][0]
    if platform == "RNAseq":
        counts = pd.read_csv(DATA / f"{study}_raw_counts.txt.gz", sep="\t", index_col=0)[meta.column]
        info = pd.read_csv(DATA / "Homo_sapiens.gene_info.gz", sep="\t", usecols=["Symbol","dbXrefs"])
        info["ensembl"] = info.dbXrefs.str.findall(r"Ensembl:(ENSG\d+)(?=\||$)")
        pairs = info.explode("ensembl")[["ensembl","Symbol"]].dropna().drop_duplicates()
        mapping = pairs[~pairs.ensembl.duplicated(False)].set_index("ensembl").Symbol
        symbols = counts.index.str.split(".").str[0].map(mapping)
        total = counts.sum(axis=0)
        counts = counts.groupby(symbols).sum()
        return np.log2(1 + counts.divide(total, axis=1) * 1e6)
    array = pd.read_csv(DATA / f"{study}_series_matrix.txt.gz", sep="\t", comment="!", index_col=0)[meta.column]
    path = DATA / f"{platform}.annot.gz"
    with gzip.open(path, "rt", encoding="utf8") as f:
        skip = next(i for i,line in enumerate(f) if line.startswith("ID\t"))
    annot = pd.read_csv(path, sep="\t", skiprows=skip, comment="!", usecols=["ID","Gene symbol"],dtype=str).dropna()
    annot = annot[annot["Gene symbol"].str.fullmatch(r"[A-Za-z0-9_.-]+")].drop_duplicates()
    mapping = annot[~annot.ID.duplicated(False)].set_index("ID")["Gene symbol"]
    if study == "GSE20697":
        array = np.log2(array)
    return array.groupby(array.index.map(mapping)).median()


def main():
    samples, native = {}, {}
    for study, (_, _, _, expected) in STUDIES.items():
        meta = read_samples(study)
        assert meta.groupby("hour").size().reindex(TIMES).tolist() == expected
        assert meta.gsm.is_unique and meta.column.is_unique
        samples[study] = meta
        native[study] = load_native(study, meta)
    genes = sorted(set.intersection(*(set(d.index) for d in native.values())))
    shape = len(STUDIES), len(TIMES), 6, len(genes)
    rep = np.full(shape, np.nan, np.float32)
    rep_native = np.full(shape, np.nan, np.float32)
    for i, study in enumerate(STUDIES):
        values = native[study].loc[genes]
        assert np.isfinite(values.to_numpy()).all()
        ranks = (values.rank(axis=0, method="average") - 1)/(len(genes)-1)
        for t, hour in enumerate(TIMES):
            cols = samples[study].loc[samples[study].hour == hour, "column"]
            rep[i,t,:len(cols)] = ranks[cols].to_numpy().T
            rep_native[i,t,:len(cols)] = values[cols].to_numpy().T
    ids = np.asarray(list(STUDIES))
    target = DATA / "human_adipogenesis.npz"
    np.savez_compressed(target, ids=ids, groups=ids, genes=np.asarray(genes),times=np.asarray(TIMES),
                        rep=rep,x=np.nanmean(rep,axis=2),rep_native=rep_native,x_native=np.nanmean(rep_native,axis=2))
    meta = pd.concat(samples.values(), ignore_index=True)
    meta.to_csv(OUT / "human_adipogenesis_samples.tsv",sep="\t",index=False)
    files = sorted({f"{s}_series_matrix.txt.gz" for s in STUDIES} | {"GPL570.annot.gz","GPL6947.annot.gz","Homo_sapiens.gene_info.gz","GSE249195_raw_counts.txt.gz"})
    audit = dict(studies=list(STUDIES), common_symbols=len(genes), arrays_shape=list(shape), profile_count=len(meta),
                 time_hours=TIMES, study_time_replicates={s: v[3] for s,v in STUDIES.items()},
                 input_sha256={f: hashlib.sha256((DATA/f).read_bytes()).hexdigest() for f in files},
                 npz_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    with np.load(target,allow_pickle=False) as z:
        assert np.array_equal(np.nanmean(z["rep"], axis=2),z["x"])
        assert np.isfinite(z["rep"][:,:,:,0]).sum() == len(meta)
        assert z["rep"].shape == shape and len(set(z["groups"])) == len(STUDIES)
    (OUT/"human_adipogenesis_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(target, shape, len(meta))

if __name__ == "__main__":
    main()
