"""Read only the existing human experiments' starting cells from the original public sparse matrix."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import h5py
import numpy as np
import pandas as pd
from clonal_fastmeta import Cached


def warm(source,ds,spans):
    stride=ds.chunks[0]
    chunks={j for lo,hi in spans for j in range(lo//stride,(hi-1)//stride+1) if hi>lo}
    pages=set()
    for j in sorted(chunks):
        info=ds.id.get_chunk_info_by_coord((int(j*stride),))
        pages.update(range(info.byte_offset//source.block,(info.byte_offset+info.size-1)//source.block+1))
    def read(j):
        for t in range(6):
            try:
                return len(source.piece(j))
            except OSError:
                if t==5:raise
                time.sleep(1+t)
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(read,sorted(pages)))
    print(ds.name,len(chunks),len(pages),flush=True)


groups=np.load("/root/autodl-tmp/lcw_state_law.6orkOt2q/clonal/groups.npz")
families=np.load("../ancestry/chspc-observed-types.npz")["unit"]
order=[]
for well in families:
    bag=np.flatnonzero(groups["well"]==well)
    start=bag[np.argmin(groups["time"][bag])]
    order.append(groups["raw_rows"][groups["offsets"][start]:groups["offsets"][start+1]])
rows=np.unique(np.concatenate(order))
print("initial cells",len(rows),flush=True)
with Cached() as f,h5py.File(f,"r") as h:
    indptr=h["X/indptr"][:]
    spans=[(int(indptr[r]),int(indptr[r+1])) for r in rows]
    for key in ("data","indices"):warm(f,h["X/"+key],spans)
    axis=h["var/_index"][:].astype(str)
    panel=pd.read_csv("/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv",sep="\t")
    lut={g:i for i,g in enumerate(axis)}
    ids=[lut[g] for g in panel.gene_symbol if g in lut]
    assert len(ids)==len(set(ids)) and len(ids)>1000
    col=np.full(len(axis),-1);col[ids]=np.arange(len(ids))
    expr=[];lib=[]
    for lo,hi in spans:
        dat=h["X/data"][lo:hi];rawix=h["X/indices"][lo:hi]
        assert (dat>=0).all() and np.allclose(np.round(dat),dat) and dat.sum()>0
        ii=col[rawix]; valid=ii>=0
        x=np.bincount(ii[valid],weights=dat[valid],minlength=len(ids))
        lib.append(dat.sum());expr.append(np.log1p(x*1e4/dat.sum()))
expr=np.array(expr); means=np.stack([expr[np.searchsorted(rows,rr)].mean(0) for rr in order])
old=np.load("../ancestry/chspc-observed-types.npz")
np.savez_compressed("../ancestry/chspc-RNA.npz",**{k:old[k] for k in old.files if k!="x"},x=means)
np.savez_compressed("origin-check.npz",row=rows,library=lib,symbol=axis[ids],rna=expr)
print("families, genes",means.shape,flush=True)
