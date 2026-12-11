"""Link mouse RNA runs to GEO and the official per-run reanalysis counts."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import numpy as np
import pandas as pd

from load_a549 import source


def prepare(series, catalog, sources, raw, out):
    root=raw/series
    root.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    rows=pd.read_csv(sources/(series+".selected.tsv"),sep="\t",dtype=str)
    counts_index=pd.read_csv(catalog,sep="\t",dtype=str).query("series==@series")
    data=rows.merge(counts_index,on=["gsm","run"],validate="one_to_one")
    assert len(data)==len(rows)==len(counts_index)
    def load(row):
        path=source(root,row.url,hashlib.md5,row.md5)
        table=pd.read_csv(path,sep="\t",dtype={"Geneid":str})
        assert table.columns.tolist()==["Geneid",row.run+"_count"] and table.Geneid.is_unique
        return table.set_index("Geneid").iloc[:,0]
    with ThreadPoolExecutor(5) as pool:
        tables=list(pool.map(load,data.itertuples()))
    order=tables[0].index
    assert all(set(t.index)==set(order) for t in tables)
    counts=np.stack([t.reindex(order).to_numpy(float) for t in tables])
    assert np.isfinite(counts).all() and counts.min()>=0 and counts.sum(1).min()>0
    y=np.log1p(counts*1e6/counts.sum(1)[:,None])
    ids=order.to_numpy(str)
    scope={}
    def save(name,mask,h,a,units):
        np.savez_compressed(out/(name+".npz"),gene=ids,expression=y[mask],counts=counts[mask],unit=np.array(units)[mask],
          history=np.asarray(h,int)[mask],suffix=np.asarray(a,int)[mask],stage=np.asarray(a,int)[mask],
          gsm=data.gsm.to_numpy(str)[mask],run=data.run.to_numpy(str)[mask])
        scope[name]=int(np.sum(mask))
    if series=="GSE212776":
        parts=[re.fullmatch(r"rna, (urf|adf)_(f|re), ([123])",t,re.I).groups() for t in data.title]
        save("liver",np.ones(len(data),bool),[t[0].lower()=="adf" for t in parts],
             [t[1].lower()=="re" for t in parts],[t[2] for t in parts])
        interpretation="Female mice with 4-week prior URF/ADF, killed after 24h fast or 24h subsequent refeeding. Twelve separate animals, three per condition; numbered quartets are analysis blocks, not matched animals or same-hour endpoints."
    else:
        meta_path=sources/(series+".series.txt.gz")
        meta=dict((v[0],v[1:]) for v in csv.reader(io.StringIO(gzip.decompress(meta_path.read_bytes()).decode()),delimiter="\t") if len(v)>1)
        by_gsm=dict(zip(meta["!Sample_geo_accession"],meta["!Sample_supplementary_file_1"]))
        patterns={"geo":(data.title.tolist(),r"C10_(Cebpa|Control)6h(_Chase6d)?(_Cebpa13h)?_RNAseq_Bio([123])"),
                  "filename":([by_gsm[s].split("_C10_")[-1] for s in data.gsm],r"(Cebpa|Ct)6h(Chase6d)?(Cebpa13h)?_Bio([123])\.bam\.bw")}
        labels={}
        for tag,(titles,regex) in patterns.items():
            parts=[re.fullmatch(regex,t).groups() for t in titles]
            h=np.array([int(t[0]=="Cebpa") for t in parts])
            stage=np.array([int(t[1] is not None)+int(t[2] is not None) for t in parts])
            units=np.array([t[3] for t in parts])
            key="c10" if tag=="geo" else "c10_filename"
            save(key+"_trajectory",np.ones(len(data),bool),h,stage,units)
            save(key,stage>0,h,stage-1,units)
            labels[tag]=list(zip(h.tolist(),stage.tolist(),units.tolist()))
        scope["sample_label_disagreements"]=int(sum(a!=b for a,b in zip(labels['geo'],labels['filename'])))
        interpretation="GEO titles/time and supplementary filename conditions differ. Both assignments are sensitivity analyses of the same reads. Stage 0 first 6h, stage 1 six-day chase, stage 2 metadata reports subsequent 13h induction. No matched 13h vehicle endpoint. Cross-time culture pairing is unverified."
    receipt=dict(study=series,scale="log1p CPM by entire NCBI gene count library, unique NCBI GeneID",genes=len(ids),
        interpretation=interpretation,outputs=scope,libraries=data.to_dict(orient="records"),source_manifest_sha256=hashlib.sha256(catalog.read_bytes()).hexdigest())
    (out/(series+".source.json")).write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("catalog","sources","raw","out"):parser.add_argument("--"+k,type=Path,required=True)
    args=parser.parse_args()
    for study in ("GSE212776","GSE72488"):prepare(study,args.catalog,args.sources,args.raw,args.out)

