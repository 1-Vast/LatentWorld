"""Join GEO Salmon columns to vehicle iMyoD1 samples and NCBI-approved mouse symbols."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


SERIES = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE309nnn/GSE309939/"
SOFT = "GSE309939_family.soft.gz"
EARLY = "GSE309939_salmon.merged.transcript_counts.tsv.gz"
LATE = "GSE309939_48_120h_diff_plusminusdox_salmon.merged.transcript_counts.tsv.gz"
GENE_INFO = "Mus_musculus.gene_info.gz"
FILES = {SOFT: SERIES+"soft/"+SOFT, EARLY: SERIES+"suppl/"+EARLY, LATE: SERIES+"suppl/"+LATE,
         GENE_INFO: "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/"+GENE_INFO}
HOURS = {"no differentiation": 0, "24 h serum starvation": 24, "48 h serum starvation": 48}


def hash_file(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def selected_samples(raw):
    blocks = gzip.decompress((raw/SOFT).read_bytes()).decode().split("^SAMPLE = ")[1:]
    samples = []
    for block in blocks:
        fields = defaultdict(list)
        lines = block.splitlines()
        for line in lines:
            if " = " in line:
                key, value = line.split(" = ",1)
                fields[key].append(value)
        title = fields["!Sample_title"][0]
        sel = re.fullmatch(r"C2C12 cells, iMyoD1, (.*), untreated, RNA-seq biol rep ([1-3])",title)
        if not sel or sel[1] not in HOURS:
            continue
        samples.append(dict(gsm=lines[0],hour=HOURS[sel[1]],rep=int(sel[2]),title=title,
                            characteristics=fields["!Sample_characteristics_ch1"],
                            gsm_processing=fields["!Sample_data_processing"],
                            biosample=next(x for x in fields["!Sample_relation"] if x.startswith("BioSample")),
                            library=next(x.split("Library name: ",1)[1] for x in fields["!Sample_description"]
                                         if x.startswith("Library name: "))))
    assert sorted((s["hour"],s["rep"]) for s in samples)==[(h,i) for h in (0,24,48) for i in (1,2,3)]
    assert len({s["biosample"] for s in samples})==9
    return sorted(samples,key=lambda s:(s["hour"],s["rep"]))


def ncbi_map(raw):
    by_id=defaultdict(set)
    with gzip.open(raw/GENE_INFO,"rt",encoding="utf-8") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            sym=row["Symbol_from_nomenclature_authority"]
            if row["#tax_id"]!="10090" or sym=="-":
                continue
            for ref in row["dbXrefs"].split("|"):
                if ref.startswith("Ensembl:ENSMUSG"):
                    by_id[ref.split(":")[1]].add((row["GeneID"],sym))
    return {key:next(iter(vals)) for key,vals in by_id.items() if len(vals)==1}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    samples=selected_samples(args.raw)
    idmap=ncbi_map(args.raw)
    frames={}
    for fname,hours in ((EARLY,(0,24)),(LATE,(48,))):
        libs=[s["library"] for s in samples if s["hour"] in hours]
        t=pd.read_csv(args.raw/fname,sep="\t",usecols=["gene_id","tx",*libs])
        assert t["tx"].is_unique and t["gene_id"].notna().all()
        assert np.isfinite(t[libs]).all().all() and (t[libs]>=0).all().all()
        frames[fname]=t
    sets=[set(t["gene_id"]) for t in frames.values()]
    ids=set.intersection(*sets)
    keys=defaultdict(set)
    for gene in ids & idmap.keys():
        entrez,symbol=idmap[gene]
        keys[symbol].add((gene,entrez))
    symbols=sorted(symbol for symbol,values in keys.items() if len(values)==1)
    selected={next(iter(keys[symbol]))[0]:symbol for symbol in symbols}
    mapping=pd.DataFrame([(key,idmap[key][0],value) for key,value in sorted(selected.items())],
                         columns=["EnsemblGeneID","NCBI_GeneID","Symbol"])
    mapping_file=args.out/"GSE309939_gene_map.tsv.gz"
    mapping.to_csv(mapping_file,sep="\t",index=False,compression={"method":"gzip","mtime":0})
    outputs={}
    for hour in (0,24,48):
        s=[item for item in samples if item["hour"]==hour]
        libs=[item["library"] for item in s]
        f=EARLY if hour<48 else LATE
        table=frames[f]
        counts=table[libs].groupby(table["gene_id"].map(selected)).sum().reindex(symbols)
        expr=counts.to_numpy(float).T
        assert expr.shape==(3,len(symbols)) and np.isfinite(expr).all()
        out=args.out/f"GSE309939_{hour}h.npz"
        np.savez_compressed(out,genes=np.array(symbols,dtype=str),expression=expr,
                            sample_ids=np.array([x["gsm"] for x in s]),library_totals=table[libs].sum().to_numpy(float))
        outputs[str(hour)]=dict(file=out.name,sha256=hash_file(out),shape=list(expr.shape),author_file=f)
    manifest=dict(series="GSE309939",samples=samples,
                  matrix_unit="Author transcript estimates summed by official gene symbol; unlogged; no library-size scaling applied.",
                  reference="Author's mm10 Salmon transcript-to-gene column; stable gene IDs uniquely joined to NCBI mouse official symbols.",
                  files={k:dict(url=v,sha256=hash_file(args.raw/k),bytes=(args.raw/k).stat().st_size) for k,v in FILES.items()},
                  stable_ids_per_table=[len(s) for s in sets],shared_stable_ids=len(ids),official_unique=len(symbols),
                  mapping_sha256=hash_file(mapping_file),outputs=outputs)
    (args.out/"GSE309939_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(samples=len(samples),genes=len(symbols),files={k:v["file"] for k,v in outputs.items()})))


if __name__=="__main__":
    main()
