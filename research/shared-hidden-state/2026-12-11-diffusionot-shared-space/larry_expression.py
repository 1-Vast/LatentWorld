"""Read a narrow expression panel from a hashed public gzip stream."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import io
import json

import numpy as np
import pandas as pd
import requests

from larry import HERE, SOURCE_DIR, audit_outcome_isolation, folds, load, support, summarize


MARKERS = """Kit Cd34 Ly6a Procr Hlf Mecom Gata2 Lmo2 Runx1 Tal1 Cd48 Cd44
Mpo Elane Prtn3 Ctsg S100a8 S100a9 Ly6g Csf3r Ltf Retnlg
Lyz2 Csf1r Adgre1 Fcgr3 Itgam Spi1 Irf8 Cebpa Cebpe Ccr2
Klf1 Gata1 Gypa Alas2 Tfrc Hbb-bs Hba-a1 Hba-a2 Epor
Pf4 Itga2b Ppbp Vwf Mpl Gp9 Fli1
Gata3 Cd3d Cd79a Ms4a1 Il7r Cd74 H2-Aa Itgax Flt3 Siglech
Mcpt8 Cpa3 Ms4a2 Hdc Mki67 Top2a Pcna Hist1h4c
Actb B2m Rplp0 Gapdh Hprt Ubc""".split()


class RangeReader(io.RawIOBase):
    """Fetch bounded ranges concurrently and expose them in order to gzip."""
    def __init__(self,entry,jobs=6,chunk_size=8*2**20):
        self.entry=entry
        self.chunk_size=chunk_size
        self.jobs=jobs
        self.chunks=(entry["bytes"]+chunk_size-1)//chunk_size
        self.pool=ThreadPoolExecutor(max_workers=jobs)
        self.pending={i:self.pool.submit(self.fetch,i) for i in range(min(jobs,self.chunks))}
        self.current=memoryview(b"")
        self.index=0
        self.hash=sha256()

    def fetch(self,index):
        start=self.chunk_size*index
        end=min(start+self.chunk_size,self.entry["bytes"])-1
        expected=f"bytes {start}-{end}/{self.entry['bytes']}"
        for attempt in range(3):
            try:
                with requests.get(self.entry["url"]+f"?panelrange={start}",
                                  headers={"Range":f"bytes={start}-{end}"},
                                  timeout=(15,50),stream=True) as r:
                    if r.status_code!=206 or r.headers.get("Content-Range")!=expected:
                        raise ValueError(f"Invalid archive range at byte {start}: HTTP {r.status_code}")
                    data=r.raw.read(end-start+2)
                if len(data)!=end-start+1:
                    raise ValueError("Incomplete compressed block")
                return data
            except (requests.RequestException,ValueError,OSError):
                if attempt==2:
                    raise

    def readable(self):
        return True

    def readinto(self,out):
        if len(self.current)==0:
            if self.index==self.chunks:
                return 0
            data=self.pending.pop(self.index).result()
            next_index=self.index+self.jobs
            if next_index<self.chunks:
                self.pending[next_index]=self.pool.submit(self.fetch,next_index)
            self.hash.update(data)
            self.current=memoryview(data)
            self.index+=1
        n=min(len(self.current),len(out))
        out[:n]=self.current[:n]
        self.current=self.current[n:]
        return n

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)
        super().close()


def metadata(entry):
    with requests.get(entry["url"],timeout=(15,35)) as r:
        r.raise_for_status()
        data=r.content
    if len(data)!=entry["bytes"] or sha256(data).hexdigest()!=entry["sha256"]:
        raise ValueError("Public gene names differ from the pinned source")
    return gzip.decompress(data).decode("utf8").splitlines()


def extract(raw, receipt):
    gene_names=metadata(receipt["gene_names.txt.gz"])
    selected={g.casefold() for g in MARKERS}
    indices=np.array([i for i,g in enumerate(gene_names) if g.casefold() in selected])
    names=[gene_names[i] for i in indices]
    assert len(indices)>=40 and len(names)==len(set(names))
    lookup=np.full(len(gene_names),-1,dtype=int)
    lookup[indices]=np.arange(len(indices))
    keep=np.zeros(len(raw.coords),dtype=bool)
    keep[np.concatenate(list(raw.stages.values()))]=True
    x=np.zeros((len(raw.coords),len(names)),dtype="float32")
    records=0
    entry=receipt["normed_counts.mtx.gz"]
    with RangeReader(entry) as stream:
        with gzip.GzipFile(fileobj=io.BufferedReader(stream),mode="rb") as table:
            line=table.readline()
            while line.startswith(b"%"):
                line=table.readline()
            shape=tuple(map(int,line.split()))
            assert shape==(len(x),len(gene_names),95234935)
            for block in pd.read_csv(table,sep=" ",header=None,names=["i","j","v"],dtype={
                                      "i":"int32","j":"int32","v":"float32"},chunksize=800000):
                i=block.i.to_numpy()-1
                k=lookup[block.j.to_numpy()-1]
                records+=len(i)
                use=keep[i]&(k>=0)
                x[i[use],k[use]]=np.log1p(block.v.to_numpy()[use])
        archive_hash=stream.hash.hexdigest()
    assert records==shape[2] and archive_hash==entry["sha256"]
    assert np.any(x[keep]>0)
    return x,names,archive_hash


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("both","d2","all"),default="both")
    args=p.parse_args()
    receipt=json.loads((SOURCE_DIR/"larry-source.json").read_text())
    raw=load()
    expression,genes,digest=extract(raw,receipt)
    print(f"Verified full source hash and extracted {len(genes)} RNA markers",flush=True)
    raw.coords=expression
    result={"source_sha256":{**raw.digests,"expression":digest},"genes":genes,"support":support(raw)}
    for stages in (("d2","all") if args.mode=="both" else (args.mode,)):
        how="pca_"+stages
        predictions=folds(raw,encoding=how)
        summary,zero=summarize(predictions)
        result[how]={"score":summary,"zero":zero,
                     "outcome_isolation":audit_outcome_isolation(raw,predictions,encoding=how)}
        print(how+" finished",flush=True)
    (HERE/"larry_expression_scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
