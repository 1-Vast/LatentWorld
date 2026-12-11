"""Resolve missing historical symbols by exact, unique Ensembl gene identity."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("frozen_model",type=Path)
    p.add_argument("historic_annotation",type=Path)
    p.add_argument("directory",type=Path)
    args=p.parse_args()
    folder=args.directory
    with np.load(args.frozen_model,allow_pickle=False) as m:
        background=m["background"].astype(str).tolist()
        panel=m["genes"].astype(str).tolist()
    assert len(set(background))==len(background)==13305 and set(panel)<=set(background) and len(panel)==64
    historical=defaultdict(set)
    # Read only gene identity columns of the GENCODE M12 annotation in GSE108503.
    old=pd.read_csv(args.historic_annotation,sep=r"\s+",usecols=["Gene_id","Symbol"],
                    keep_default_na=False,dtype=str)
    for gene,symbol in zip(old.Gene_id,old.Symbol):
        historical[symbol].add(gene.split(".")[0])
    with gzip.open(folder/"GSE309939_gene_map.tsv.gz","rt") as file:
        current={r["EnsemblGeneID"]:(r["Symbol"],r["NCBI_GeneID"]) for r in csv.DictReader(file,delimiter="\t")}
    inverse={symbol:(gid,ncbi) for gid,(symbol,ncbi) in current.items()}
    assert len(inverse)==len(current)
    direct=set(background)&set(inverse)
    candidate={}
    for symbol in background:
        if symbol not in direct and len(historical[symbol])==1:
            stable=next(iter(historical[symbol]))
            if stable in current and current[stable][0] not in direct:
                candidate[symbol]=current[stable][0]
    uses=Counter(candidate.values())
    rows=[]
    for symbol in background:
        alias=candidate.get(symbol)
        if symbol in direct:
            source,category=symbol,"exact_symbol"
        elif alias is not None and uses[alias]==1:
            source,category=alias,"exact_stable_id"
        else:
            source,category="","unresolved"
        stable,ncbi=inverse[source] if source else ("","")
        rows.append(dict(frozen_symbol=symbol,author_stable_ids="|".join(sorted(historical[symbol])),
                         source_symbol=source,stable_id=stable,ncbi_gene_id=ncbi,rule=category,
                         required_for_score=int(symbol in panel)))
    assigned=[r for r in rows if r["source_symbol"]]
    assert len(set(r["source_symbol"] for r in assigned))==len(assigned)
    lookup=folder/"GSE309939_coordinate_map.tsv.gz"
    pd.DataFrame(rows).to_csv(lookup,sep="\t",index=False,compression={"method":"gzip","mtime":0})
    outputs={}
    for h in (0,24,48):
        raw=folder/f"GSE309939_{h}h.npz"
        with np.load(raw,allow_pickle=False) as m:
            index={s:i for i,s in enumerate(m["genes"])}
            assert set(index)==set(inverse)
            positions=[index[r["source_symbol"]] for r in assigned]
            genes=np.array([r["frozen_symbol"] for r in assigned])
            path=folder/f"GSE309939_{h}h_frozen.npz"
            np.savez_compressed(path,genes=genes,expression=m["expression"][:,positions],
                                sample_ids=m["sample_ids"],library_totals=m["library_totals"])
        outputs[h]=dict(file=path.name,input_hash=digest(raw),sha256=digest(path))
    missing=[r["frozen_symbol"] for r in rows if r["required_for_score"] and not r["source_symbol"]]
    info=dict(frozen_model_sha256=digest(args.frozen_model),background_n=len(background),
              annotation_file=args.historic_annotation.name,historical_annotation_sha256=digest(args.historic_annotation),
              old_coordinate_rules=dict(Counter(r["rule"] for r in rows)),gene_panel=len(panel),
              required_aliases=[r for r in rows if r["required_for_score"] and r["rule"]=="exact_stable_id"],
              required_missing=missing,coordinate_map_sha256=digest(lookup),outputs=outputs)
    (folder/"GSE309939_coordinate_manifest.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:info[k] for k in ("old_coordinate_rules","required_aliases","required_missing")}))


if __name__=="__main__":
    main()
