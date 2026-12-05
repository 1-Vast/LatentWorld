"""Aggregate the released RNA counts by patient before loading functional outcomes."""
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter
import os
import numpy as np


def main():
    source = Path("SC_raw_counts_matrix.txt")
    assert source.stat().st_size==json.loads(Path(str(source)+".json").read_text())["bytes"]
    with open("SC_metadata_matrix.txt",newline="") as stream:
        meta = list(csv.DictReader(stream,delimiter="\t"))
    profiles = {row["X"]:row for row in meta}
    assert len(profiles)==len(meta)
    axis = np.load("/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz",allow_pickle=False)
    genes, symbols = [axis[z].astype(str).tolist() for z in ("genes","symbols")]
    tally = Counter(symbols)
    lookup = {v:i for i,v in enumerate(symbols) if v and tally[v]==1}
    mult = Counter()
    with source.open("rb") as stream:
        columns = stream.readline().decode().rstrip("\r\n").split("\t")[1:]
        assert len(set(columns))==len(columns) and set(columns)==set(profiles)
        cells = [profiles[b] for b in columns]
        total = np.zeros(len(cells),dtype=np.int64)
        matrix = np.zeros((len(genes),len(cells)),dtype=np.int32)
        nrow = 0
        for row in stream:
            symbol,record = row.split(b"\t",1)
            value = np.fromstring(record,sep="\t",dtype=np.int32)
            assert len(value)==len(total) and value.min()>=0
            total+=value
            nrow+=1
            name=symbol.decode()
            if name in lookup:
                mult[name]+=1
                matrix[lookup[name]]=value
    valid = [i for i,s in enumerate(symbols) if mult[s]==1]
    assert len(valid)>1000
    meta_total=np.array([float(x["nCount_RNA"]) for x in cells])
    qc=np.array([x["qc_filtering"]=="Pass" for x in cells])
    assert (total[qc]>0).all()
    groups=sorted({(x["sample"],x["batch"]) for i,x in enumerate(cells) if qc[i]})
    mean=[]; dispersion=[];sizes=[]
    for patient,batch in groups:
        idx = np.array([i for i,x in enumerate(cells) if qc[i] and (x["sample"],x["batch"])==(patient,batch)])
        normalized=np.log1p(matrix[np.ix_(valid,idx)]*(1e4/total[idx]))
        mean.append(normalized.mean(axis=1));dispersion.append(normalized.std(axis=1));sizes.append(len(idx))
    kept_genes=[genes[i] for i in valid]
    np.savez_compressed("features.writing.npz",genes=np.array(kept_genes,dtype=str),patients=np.array([g[0] for g in groups],dtype=str),
        sample_ids=np.array(["/".join(g) for g in groups],dtype=str),mean=np.stack(mean),dispersion=np.stack(dispersion),n_cells=sizes)
    os.replace("features.writing.npz","features.npz")
    receipt=dict(matrix_rows=nrow,matrix_cols=len(cells),pass_cells=int(qc.sum()),official_axis=len(genes),
        matched_unique_symbols=len(valid),missing_or_duplicate=[s for i,s in enumerate(symbols) if i not in valid],
        max_abs_total_diff=float(max(abs(total-meta_total))),pass_exact_total=int(np.sum(qc&(total==meta_total))),
        per_sample={"/".join(g):n for g,n in zip(groups,sizes)},feature_sha256=hashlib.sha256(Path("features.npz").read_bytes()).hexdigest())
    Path("features.json").write_text(json.dumps(receipt,indent=2))
    print({k:v for k,v in receipt.items() if k not in ("missing_or_duplicate","per_sample")})


if __name__=="__main__":
    main()
