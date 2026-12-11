"""Recover the published Cano-Gamez matrices from selected official ZIP members."""

import argparse
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import openpyxl
import pandas as pd
import requests
from scipy.io import mmread


BASE = "https://ftp.ebi.ac.uk/biostudies/fire/S-BSST/978/S-BSST2978/Files/"
SC = "scRNAseq.zip"
BULK = "bulk_RNAseq-20260511T152800Z-3-001.zip"
ARCHIVE_BYTES = {SC: 8027321152, BULK: 4462172}
# Published ZIP directory, including data offset, compressed/uncompressed sizes and CRC32.
MEMBERS = {
    "metadata.txt": (SC,7589329903,2226950,6215125,0xbcf96546),
    "genes.tsv": (SC,7591557531,81225,166295,0xa25f4762),
    "barcodes.tsv": (SC,7591639445,250973,1171831,0xf3e7e5ce),
    "raw_UMIs.mtx": (SC,7591891110,435427963,1889493198,0xa2260219),
    "bulk_metadata.txt": (BULK,147,1087,4653,0x9b16c75d),
    "bulk_counts.txt": (BULK,1401,4460403,15205526,0xbe7efde5),
}
MARKERS = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7156481.1/41467_2020_15543_MOESM9_ESM.xlsx"
MARKER_SHA256 = "e521bcd5b17e3d1a810859ecba38e772c1b46ea1e77ea31aafafe89ef681e509"
PROGRAMS = ["iTreg","Th2","Th1","Th17","IFNB"]


def crc(path):
    value = 0
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4 << 20), b""):
            value = zlib.crc32(block,value)
    return value


def fetch_member(raw, name):
    archive, offset, packed, expanded, expected = MEMBERS[name]
    dest = raw / name
    if dest.is_file() and dest.stat().st_size == expanded and crc(dest) == expected:
        return
    payload = raw / (name + ".deflate.part")
    start = payload.stat().st_size if payload.exists() else 0
    if start > packed:
        raise ValueError(f"Oversized partial download: {payload}")
    if start < packed:
        span = f"{offset+start}-{offset+packed-1}"
        with requests.get(BASE+archive, headers={"Range":"bytes="+span,"Accept-Encoding":"identity"},
                          stream=True, timeout=(30,120)) as response:
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {span}/{ARCHIVE_BYTES[archive]}":
                raise ValueError(f"Range response does not identify registered member: {name}")
            with payload.open("ab") as f:
                for block in response.iter_content(1 << 20):
                    f.write(block)
    if payload.stat().st_size != packed:
        raise ValueError(f"Incomplete range; rerun to resume {name}")
    part = raw / (name + ".expanded.part")
    unpack = zlib.decompressobj(-15)
    with payload.open("rb") as f, part.open("wb") as g:
        for block in iter(lambda:f.read(1 << 20), b""):
            g.write(unpack.decompress(block))
        g.write(unpack.flush())
    if not unpack.eof or part.stat().st_size != expanded or crc(part) != expected:
        raise ValueError(f"Published member integrity mismatch: {name}")
    part.replace(dest)
    payload.unlink()


def bulk(raw, out):
    meta = pd.read_csv(raw/"bulk_metadata.txt",sep="\t",index_col=0,dtype=str)
    expr = pd.read_csv(raw/"bulk_counts.txt",sep="\t",index_col=0)
    sample = meta["sample_id"].to_numpy(dtype=str)
    if len(sample) != 94 or len(set(sample)) != 94 or set(expr) != set(sample) or not expr.index.is_unique:
        raise ValueError("Bulk library / feature axis mismatch")
    counts = expr.loc[:,sample].to_numpy(dtype=np.int32).T
    np.savez_compressed(out/"bulk.npz",counts=counts,gene_id=expr.index.to_numpy(dtype=str),sample=sample,
                        donor=meta.donor_id.to_numpy(dtype=str),cell_type=meta.cell_type.to_numpy(dtype=str),
                        history=meta.cytokine_condition.to_numpy(dtype=str),
                        hours=meta.stimulation_time.map({"16h":16,"5d":120}).to_numpy(dtype=int),
                        culture_batch=meta.cell_culture_batch.to_numpy(dtype=str),
                        sequencing_batch=meta.sequencing_batch.to_numpy(dtype=str))
    meta.to_csv(out/"bulk_samples.tsv",sep="\t",index_label="author_row")
    return {"samples":len(sample),"genes":len(expr),"donors":sorted(meta.donor_id.unique().tolist())}


def marker_indices(raw, genes):
    ann = raw/"Supplementary_Data_5.xlsx"
    if not ann.is_file():
        r = requests.get(MARKERS,timeout=45)
        r.raise_for_status()
        ann.write_bytes(r.content)
    if hashlib.sha256(ann.read_bytes()).hexdigest() != MARKER_SHA256:
        raise ValueError("Unexpected Supplementary Data 5")
    w = openpyxl.load_workbook(ann, read_only=True, data_only=True)
    rows = list(w["Data S5, TN signatures"].values)[3:]
    marker = {}
    coverage = {}
    for key, n in zip(PROGRAMS,(10,20,5,20,50)):
        wanted = {str(row[1]) for row in rows if row[0]==key}
        if len(wanted) != n:
            raise ValueError(f"Incomplete published gene set {key}")
        marker[key] = np.flatnonzero(np.isin(genes,list(wanted)))
        found = genes[marker[key]]
        if not len(found) or len(np.unique(found)) != len(found):
            raise ValueError(f"Missing or duplicated program mapping in {key}")
        coverage[key] = {"matched":found.tolist(),"missing":sorted(wanted-set(found))}
    w.close()
    return marker, coverage


def program_scores(counts, marker):
    # Expected recovery-curve area in the top 5% of genes, averaging ties in UMI
    # counts inside each cell. Zero-count genes take part in the last tie group.
    n_genes,n_cells = counts.shape
    top = int(np.ceil(.05*n_genes))
    indices = np.concatenate([marker[p] for p in PROGRAMS])
    length = np.array([len(marker[p]) for p in PROGRAMS])
    starts = np.r_[0,length.cumsum()[:-1]]
    m = np.minimum(length,top)
    maximum = m*(2*top-m+1)/2
    score = np.empty((n_cells,len(PROGRAMS)),dtype=np.float64)
    for j in range(n_cells):
        left,right = counts.indptr[j:j+2]
        ix = counts.indices[left:right]
        v = counts.data[left:right]
        if len(ix)==0 or v.min()<=0:
            raise ValueError(f"Empty or nonpositive UMI records in cell {j}")
        levels = np.bincount(v)
        levels[0] = n_genes-len(v)
        pos = ix.searchsorted(indices)
        hit = (pos<len(ix)) & (ix[np.minimum(pos,len(ix)-1)]==indices)
        value = np.zeros(len(indices),dtype=int)
        value[hit] = v[pos[hit]]
        above = n_genes - np.cumsum(levels)[value]
        depth = np.maximum(top-above,0)
        retained = np.minimum(levels[value],depth)
        expected = retained*(2*depth-retained+1)/(2*levels[value])
        score[j] = np.add.reduceat(expected,starts)/maximum
    return score,top


def single(raw,out):
    meta = pd.read_csv(raw/"metadata.txt",sep="\t",index_col=0)
    genes = np.asarray((raw/"genes.tsv").read_text(encoding="utf8").splitlines(),dtype=str)
    cells = np.asarray((raw/"barcodes.tsv").read_text(encoding="utf8").splitlines(),dtype=str)
    if not meta.index.is_unique or len(set(cells))!=len(cells) or set(meta.index)!=set(cells):
        raise ValueError("Single-cell barcode mismatch")
    meta = meta.loc[cells]
    if set(meta["donor.id"])!={"D1","D2","D3","D4"}:
        raise ValueError("Unexpected donor labels")
    counts = mmread(raw/"raw_UMIs.mtx").tocsc()
    if counts.shape!=(len(genes),len(cells)) or counts.shape!=(20953,43112) or counts.nnz!=143951859:
        raise ValueError("Unexpected single-cell matrix dimensions or nonzero count")
    counts.sort_indices()
    marker,coverage = marker_indices(raw,genes)
    score,top = program_scores(counts,marker)
    np.savez_compressed(out/"single.npz",score=score,program=np.array(PROGRAMS),cell=cells,
                        donor=meta["donor.id"].to_numpy(dtype=str),history=meta["cytokine.condition"].to_numpy(dtype=str),
                        cell_type=meta["cell.type"].to_numpy(dtype=str),batch=meta["batch.10X"].to_numpy(dtype=str),
                        time_label=np.full(len(cells),"5d"))
    group = meta.groupby(["donor.id","cell.type","cytokine.condition","batch.10X"],observed=True).size()
    group.rename("cells").to_csv(out/"single_groups.tsv",sep="\t")
    return dict(n_cells=len(cells),n_genes=len(genes),top_rank=top,signature_coverage=coverage,
                known_nonidentity="Expected tie-averaged rank recovery score; SUM-seq published whole-cohort ranks.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bulk-only",action="store_true",help="Prepare the two-time bulk matrix only")
    args=parser.parse_args()
    args.raw.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    for name in ("bulk_metadata.txt","bulk_counts.txt"):
        fetch_member(args.raw,name)
    audit={"accession":"S-BSST2978","bulk":bulk(args.raw,args.out)}
    if not args.bulk_only:
        for name in ("metadata.txt","genes.tsv","barcodes.tsv","raw_UMIs.mtx"):
            fetch_member(args.raw,name)
        audit["single"]=single(args.raw,args.out)
    name="bulk_receipt.json" if args.bulk_only else "receipt.json"
    (args.out/name).write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n",encoding="utf8")
