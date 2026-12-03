"""Attach unambiguous NCBI Gene symbols to the fixed human panel without using any scores."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gene_info",type=Path);ap.add_argument("panel",type=Path);ap.add_argument("out",type=Path)
    args=ap.parse_args()
    genes=json.loads(args.panel.read_text())["genes_in_prior_order"]
    found={v:set() for v in genes}
    with gzip.open(args.gene_info,"rt",encoding="utf-8") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            for id_ in row["dbXrefs"].split("|"):
                id_=id_.removeprefix("Ensembl:")
                if id_ in found:
                    found[id_].add((row["Symbol"],row["GeneID"]))
    source="https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
    result=dict(source=source,sha256=hashlib.sha256(args.gene_info.read_bytes()).hexdigest(),
        features={k:(dict(zip(("symbol","gene_id"),next(iter(v)))) if len(v)==1 else None) for k,v in found.items()})
    args.out.write_text(json.dumps(result,indent=2)+"\n")
