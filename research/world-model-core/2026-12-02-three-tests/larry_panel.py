"""Extract prospective clone branch panels in two memory-bounded Matrix Market passes."""
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread

ROOT=Path(__file__).resolve().parent
SRC=ROOT/"larry-source"


def chunks():
    with gzip.open(SRC/"normed_counts.mtx.gz","rb") as f:
        line=f.readline()
        while line.startswith(b"%"):line=f.readline()
        assert tuple(map(int,line.split()))==(65075,25289,95234935)
        for rows in pd.read_csv(f,sep=" ",header=None,names=["i","j","v"],dtype={"i":"int32","j":"int32","v":"float32"},chunksize=400000):
            yield rows.i.to_numpy()-1, rows.j.to_numpy()-1, np.log1p(rows.v.to_numpy())


def main():
    meta=pd.read_csv(SRC/"metadata.txt.gz",sep="\t")
    mat=mmread(SRC/"clone_matrix.mtx.gz").tocsc()
    one=np.diff(mat.indptr)==1
    clone=np.full(len(meta),-1)
    clone[one]=mat.indices[mat.indptr[:-1][one]]
    days=meta["Time point"].to_numpy()
    condition=meta["Cytokine condition"].to_numpy()
    n=mat.shape[0]
    def sample(a,b):
        stage=np.full(len(meta),-1)
        stage[days==2]=0
        for j,(day,arm) in enumerate(((4,a),(4,b),(6,a),(6,b)),1):
            stage[(days==day)&(condition==arm)]=j
        ok=one&(stage>=0)
        count=np.bincount(5*clone[ok]+stage[ok],minlength=n*5).reshape(n,5)
        return stage,count
    pairs=list(itertools.combinations(sorted(set(condition)),2))
    cover={k:int(np.all(sample(*k)[1]>0,axis=1).sum()) for k in pairs}
    a,b=max(pairs,key=lambda k:cover[k])
    stage,count=sample(a,b)
    complete=np.all(count>0,axis=1)
    paired=np.all(count[:,[0,3,4]]>0,axis=1)
    split=np.full(n,"train",dtype="U5")
    # Balance completeness strata without consulting RNA or any predicted result.
    for mask in (complete,paired&~complete,~paired):
        ids=sorted(np.flatnonzero(mask),key=lambda i:hashlib.sha256(f"clone-{i}".encode()).digest())
        split[ids[3::5]]="dev";split[ids[4::5]]="test"
    training=one&(days==2)&(split[clone]=="train")
    gene=np.loadtxt(SRC/"gene_names.txt.gz",dtype=str,encoding="utf-8")
    abundance=np.zeros(len(gene))
    for i,j,v in chunks():
        use=training[i]
        abundance+=np.bincount(j[use],weights=v[use],minlength=len(gene))
    allowed=np.array([not g.lower().startswith(("mt-","rpl","rps")) for g in gene])
    chosen=np.argsort(-np.where(allowed,abundance,-np.inf),kind="stable")[:128]
    loc=np.full(len(gene),-1);loc[chosen]=np.arange(128)
    sums=np.zeros((n*5,128))
    cellok=one&(stage>=0)
    for i,j,v in chunks():
        ok=cellok[i]&(loc[j]>=0)
        ii=i[ok]
        np.add.at(sums,(5*clone[ii]+stage[ii],loc[j[ok]]),v[ok])
    y=sums.reshape(n,5,-1)/np.maximum(count[:,:,None],1)
    keep=count.sum(1)>0
    np.savez_compressed(ROOT/"larry.npz",x=y[keep],count=count[keep],split=split[keep],clone=np.flatnonzero(keep),
                        gene=gene[chosen],gene_idx=chosen,arms=[a,b])
    report=dict(arms=[a,b],unique_clone_cells=int(one.sum()),total_cells=len(meta),
                coverage={" | ".join(k):v for k,v in cover.items()},full=int(complete.sum()),paired=int(paired.sum()),
                counts={part:[int((mask&(split==part)).sum()) for mask in (paired,complete)] for part in ("train","dev","test")})
    (ROOT/"larry-panel.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
