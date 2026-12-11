"""Prepare the three measured GSE119843 rechallenge arms and a separate washout panel."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
import pandas as pd


BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE119nnn"
ANNOT = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL10nnn/GPL10558/annot/GPL10558.annot.gz"
ANNOT_SHA = "c914fdbe1130906ce3b9c97f5a75280591c89c617c168fb687c641f683e76b45"
PHENO = {
    "GSE119843": ("02_pheno_geo_acute", "993c53436d8bd74894a2b68355f92e498ab4e9ed55ab11a82a87d2b38b497fc5"),
    "GSE119842": ("01_pheno_geo", "d028d08388dd698aebfdc6a23ae0538d97a77c7a720163187cec3f8c626d6fc0"),
}
PROBES = {"ZBTB16": ("7704", ["ILMN_1750496","ILMN_2305407","ILMN_2402817"]),
          "FKBP5": ("2289", ["ILMN_1778444"])}


def fetch(raw, url, expected=None):
    path = raw / url.rsplit("/", 1)[-1]
    if not path.exists():
        with urlopen(url, timeout=65) as r:
            data = r.read()
        gzip.decompress(data)  # validates the complete gzip member before caching
        if expected and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Unexpected checksum for "+url)
        partial = path.with_suffix(".partial")
        partial.write_bytes(data)
        partial.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected and expected != digest:
        raise ValueError("Cached checksum differs for "+url)
    return path, digest


def table(path, start, end, read_meta=False):
    metadata = {}
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            if line.strip() == start:
                break
            if read_meta and line.startswith("!Sample_"):
                key, *row = next(csv.reader([line], delimiter="\t"))
                metadata.setdefault(key, []).append(row)
        else:
            raise ValueError(f"Missing table header in {path}")
        values = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
    if values.iloc[-1,0] != end:
        raise ValueError(f"Incomplete table in {path}")
    return metadata, values.iloc[:-1]


def metadata(meta, pheno, acute):
    gsm = meta["!Sample_geo_accession"][0]
    titles = meta["!Sample_title"][0]
    assert len(gsm) == len(pheno) == len(set(gsm)) and pheno.id.is_unique
    pheno = pheno.set_index("id")
    rows = []
    for i, (sample, title) in enumerate(zip(gsm, titles)):
        sid, condition = title.split(": ")
        record = pheno.loc[sid.replace("sample", "sample_")]
        details = dict(row[i].split(": ",1) for row in meta["!Sample_characteristics_ch1"])
        assert record.platform == meta["!Sample_platform_id"][0][i] == "GPL10558"
        assert "HPC03A/07" in details["cell line"] and details["time point"]+"+"+details["treatment"] == condition
        if acute:
            h, a = record.txt.split("_")
            assert details["time point"] == {"veh":"veh+acute","dex":"Pro-diff+WO+acute"}[h]
            assert details["treatment"] == a and details["cell vial"] == record.description
            assert record.title == f"HPC_{record.description}_long_acute_{h}_{a}"
            unit = record.description
        else:
            if details["time point"] != "pro-diff+WO":
                continue
            assert record.tp == details["time point"] and record.tx == details["treatment"]
            h = record.tx
            assert record.idat in [v[i] for v in meta["!Sample_description"]]
            unit = sample
        item = dict(sample=sample, source_sample_id=record.name, title=title, chip=record.idat,
                    unit=unit, geo_vial=details["cell vial"], pheno_vial=record.description,
                    history=int(h == "dex"))
        if acute:
            item["action"] = int(a == "dex")
        rows.append(item)
    frame = pd.DataFrame(rows)
    if acute:
        assert set(frame["sample"]) == {f"GSM{i}" for i in range(3384992,3385007)}
        assert set(frame.unit) == {"9","10","11","12","13"}
        for _, group in frame.groupby("unit"):
            assert sorted(zip(group.history,group.action)) == [(0,0),(0,1),(1,1)]
    else:
        assert frame.history.value_counts().to_dict() == {1:6, 0:5}
    return frame


def build(series, annot, raw, out, hashes):
    acute = series == "GSE119843"
    pheno_name, expected = PHENO[series]
    pheno_url = f"{BASE}/{series}/suppl/{series}_{pheno_name}.txt.gz"
    matrix_url = f"{BASE}/{series}/matrix/{series}_series_matrix.txt.gz"
    pheno_file, pheno_hash = fetch(raw, pheno_url, expected)
    path, matrix_hash = fetch(raw, matrix_url)
    meta, values = table(path, "!series_matrix_table_begin", "!series_matrix_table_end", True)
    reg = metadata(meta, pd.read_csv(pheno_file, sep="\t", dtype=str), acute)
    assert values.columns[1:].to_list() == meta["!Sample_geo_accession"][0] and values.ID_REF.is_unique
    probe = values.set_index("ID_REF")[reg["sample"].to_list()].astype(float)
    assert np.isfinite(probe.to_numpy()).all()
    mapping = annot.loc[annot.index.intersection(probe.index)]
    mapping = mapping[mapping["Gene symbol"].str.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*") &
                      mapping["Gene ID"].str.fullmatch(r"\d+")]
    same_id = mapping.groupby("Gene symbol")["Gene ID"].transform("nunique") == 1
    mapping = mapping[same_id]
    expr = probe.loc[mapping.index].groupby(mapping["Gene symbol"],sort=True).median()
    columns = {k: reg[k].to_numpy(int if k in ("history","action") else str) for k in reg}
    genes = expr.index.to_numpy(str)
    assert len(genes) == len(set(genes))
    np.savez_compressed(out, expression=expr.to_numpy().T, gene=genes,
        gene_id=mapping.groupby("Gene symbol",sort=True)["Gene ID"].first().reindex(genes).to_numpy(str),
        probe=mapping.index.to_numpy(str), probe_gene=mapping["Gene symbol"].to_numpy(str),
        **columns)
    details = {}
    for gene, (gid, fixed) in PROBES.items():
        annot_match = annot[(annot["Gene symbol"] == gene) & (annot["Gene ID"] == gid)]
        assert sorted(annot_match.index) == fixed
        selected = [p for p in fixed if p in probe.index]
        if acute and ((gene=="ZBTB16" and selected!=["ILMN_2402817"]) or
                      (gene=="FKBP5" and selected!=["ILMN_1778444"])):
            raise ValueError(f"Published probe support changed for {gene}: {selected}")
        if selected:
            np.testing.assert_allclose(expr.loc[gene].to_numpy(), probe.loc[selected].median(0))
        details[gene] = dict(annotated=fixed, published=selected,
            absent_from_processed=[p for p in fixed if p not in selected],
            by_probe={p: dict(zip(reg["sample"], probe.loc[p].tolist())) for p in selected})
    out.with_suffix(".samples.tsv").write_text(reg.to_csv(index=False,sep="\t"),encoding="utf8")
    info = dict(series=series, source_sha256={**hashes, pheno_url:pheno_hash, matrix_url:matrix_hash},
        author_array_probes=len(probe), unique_annotated_genes=len(expr), libraries=len(reg),
        scale="Deposited Illumina VSN signal. Each sample's median over all retained probes with unambiguous same-gene annotation.",
        support="Author's detection filter and normalization use all samples. No further expression or concordance screen.",
        design=("Three 4 h arms in each of five cell vials. The Dex-history/vehicle-suffix arm was not measured."
                if acute else "11 washout-end samples across independent experiments. Two inconsistent vial vocabularies are retained; no connection to challenge panel. No acute action was assigned."),
        sample_order=reg["sample"].tolist(), probes=details)
    out.with_suffix(".source.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n",encoding="utf8")
    print(series, len(reg), len(probe), len(expr), flush=True)


def main(raw,out):
    raw.mkdir(parents=True,exist_ok=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    annotation, digest = fetch(raw, ANNOT, ANNOT_SHA)
    _, a = table(annotation,"!platform_table_begin","!platform_table_end")
    assert a.ID.is_unique
    a = a.set_index("ID")
    build("GSE119843",a,raw,out,{ANNOT:digest})
    build("GSE119842",a,raw,out.with_name(out.stem+"_washout.npz"),{ANNOT:digest})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True,help="Destination panels/hpc.npz")
    main(**vars(p.parse_args()))
