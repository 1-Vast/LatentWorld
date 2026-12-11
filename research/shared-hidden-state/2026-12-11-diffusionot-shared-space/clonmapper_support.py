"""Audit real clone overlap and library batches without reading the RNA matrix."""
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from chspc_metadata import HTTPRange,values


URL="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE291nnn/GSE291678/suppl/GSE291678_barcoded-tnbc-final.h5ad"
SIZE=9458751303
COLS=("sample","group","bgID","batch","n_barcodes")
HERE=Path(__file__).resolve().parent


def main():
    with HTTPRange(SIZE,url=URL) as stream,h5py.File(stream,"r") as f:
        obs=pd.DataFrame({k:values(f["obs"],k) for k in COLS})
        identity=stream.etag
        transferred=stream.bytes_received
    raw=obs[(obs.n_barcodes==1)&obs.bgID.notna()].copy()
    raw["clone"]=raw.bgID.astype(str)
    raw=raw[raw.clone.str.fullmatch(r"bg[0-9]+")]
    support={}
    for restrict in ("all_libraries","batch2_only"):
        x=raw if restrict=="all_libraries" else raw[raw.batch.astype(str)=="2"]
        table=pd.crosstab(x.clone,x.group.astype(str)).reindex(columns=["PT","250","400","30HR"],fill_value=0)
        support[restrict]={str(limit):int(np.sum((table[["PT","250","400"]].to_numpy()>=limit).all(1)))
                           for limit in (1,2,5,10,15)}
    sample=[dict(sample=str(sample),batch=str(batch),group=str(group),single_barcode_cells=len(x),
                 unique_clone_count=x.clone.nunique())
            for (sample,batch,group),x in raw.groupby(["sample","batch","group"],observed=True)]
    record=dict(source=URL,last_modified=identity,transferred_metadata_bytes=transferred,
                processed_rows=len(obs),retained_cells=len(raw),support=support,libraries=sample,
                scope="PT and endpoint dose arms overlap; 30 h at a different dose, no real matched cut.")
    (HERE/"clonmapper_support.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
