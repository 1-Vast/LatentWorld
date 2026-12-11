"""Build a complete four-snapshot panel per study from the archived GEO count matrices."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


TIMES = [0, 24, 48, 72]
FILES = {
    "GSE140244": {
        "suppl/GSE140244_rnaseq_gene_counts.txt.gz": "42b08f3fa46dc26a66f04cfe63453b7e50015e1244448936c6d84cbd7d0a1ae4",
        "suppl/GSE140244_rnaseq_meta_data.txt.gz": "1ad1ef1b8cd86c6124700b0d3f82202096c5c9dfd1f285da41da6429d0685ff7",
        "matrix/GSE140244_series_matrix.txt.gz": "61cfc128fedac0d7c1725496743749a9111bce6bff56f48215c8e07eeb461a3d",
    },
    "GSE197067": {
        "suppl/GSE197067_HTSeq_counts.csv.gz": "4253af039a19f6652000c7acc78b5e412441ebde6144830519d950106c99d5cd",
        "matrix/GSE197067_series_matrix.txt.gz": "74e6bae72bc97aa6a943f001fbafbefd124a6e6abed9be74a65ef77cc796a45b",
    },
}


def sample_table(path):
    columns = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if not row:
                continue
            if row[0] == "!Sample_title":
                columns["sample"] = row[1:]
            elif row[0] == "!Sample_geo_accession":
                columns["gsm"] = row[1:]
            elif row[0] == "!Sample_characteristics_ch1":
                entries = [s.split(": ", 1) for s in row[1:]]
                assert len({key for key, _ in entries}) == 1
                columns[entries[0][0]] = [value for _, value in entries]
    return pd.DataFrame(columns).set_index("sample", verify_integrity=True)


def build(root, study):
    base = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{study[:-3]}nnn/{study}/"
    for relative, expected in FILES[study].items():
        path = root / Path(relative).name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source hash mismatch for {path}; pinned source {base}{relative}")
    samples = sample_table(root / f"{study}_series_matrix.txt.gz")
    if study == "GSE140244":
        counts = pd.read_csv(root / f"{study}_rnaseq_gene_counts.txt.gz", sep="\t", index_col=0)
        metadata = pd.read_csv(root / f"{study}_rnaseq_meta_data.txt.gz", sep="\t").set_index("ExpressionMatrix_SampleID")
        assert set(metadata.index) == set(samples.index) == set(counts.columns)
        metadata = metadata.loc[samples.index]
        assert np.array_equal(metadata.Donor_ID, samples["donor id"])
        assert np.array_equal(metadata.Time_point.astype(str), samples["time point"])
        assert np.array_equal(metadata.Replicate, samples.replicate)
        selected = samples[samples.replicate == "A"].copy()
        selected["donor"] = selected["donor id"]
        condition = "memory CD4 T cell fixed culture protocol"
    else:
        counts = pd.read_csv(root / f"{study}_HTSeq_counts.csv.gz", index_col=0)
        assert set(samples.index) == set(counts.columns)
        selected = samples[samples.activation == "Not activated"].copy()
        selected["donor"] = "D" + selected["biological replicate"]
        assert all(name.endswith("_" + donor) for name, donor in selected.donor.items())
        condition = "unstimulated pan T cell culture"
    selected["hours"] = selected["time point"].str.removesuffix("h").astype(int)
    selected = selected[selected.hours.isin(TIMES)].reset_index()
    assert not selected.duplicated(["donor", "hours"]).any()
    complete = selected.groupby("donor").hours.nunique().eq(len(TIMES))
    rows = selected[selected.donor.isin(complete[complete].index)].sort_values(["donor", "hours"])
    donors = rows.donor.unique()
    assert len(donors) == {"GSE140244": 22, "GSE197067": 4}[study]
    assert rows.hours.tolist() == TIMES * len(donors)
    genes = counts.index.str.replace(r"\.\d+(?=_|$)", "", regex=True)
    assert genes.is_unique and genes.str.startswith("ENSG").all()
    data = counts[rows["sample"]].to_numpy().T
    assert np.issubdtype(data.dtype, np.integer) and data.min() >= 0
    depth = data.sum(axis=1)
    assert np.all(depth > 0)
    rows["library_assigned_counts"] = depth
    x = np.log1p(data * (1e6 / depth[:, None])).reshape(len(donors), len(TIMES), -1).astype(np.float32)
    destination = root / f"{study}-paired.npz"
    ids = np.array([f"{study}/{donor}" for donor in donors])
    np.savez_compressed(destination, x=x, genes=genes.to_numpy(dtype=str), times=TIMES,
                        groups=ids, ids=ids, study=study, condition=condition,
                        sources=np.array([base + name for name in FILES[study]]))
    rows[["donor", "hours", "sample", "gsm", "library_assigned_counts"]].to_csv(
        root / f"{study}-sample-map.tsv", sep="\t", index=False)
    with np.load(destination, allow_pickle=False) as check:
        assert np.isfinite(check["x"]).all() and np.array_equal(check["x"], x)
        assert np.allclose(np.expm1(check["x"].astype(float)).sum(axis=-1), 1e6, rtol=1e-6)
        assert len(set(check["groups"])) == len(donors)
    return {"study": study, "shape": x.shape, "excluded_incomplete": complete[~complete].index.tolist(),
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(), "path": str(destination)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Input GEO archives and output panels")
    args = parser.parse_args()
    print(json.dumps([build(args.directory, study) for study in FILES], indent=2))
