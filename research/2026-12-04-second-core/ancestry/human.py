"""Align human physical lineages, collection windows and starting RNA to the pair forecast."""
from pathlib import Path
import json
import sys

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


CLONAL=Path("../clonal")
GROUPS=Path("/root/autodl-tmp/lcw_state_law.6orkOt2q/clonal/groups.npz")


def column(name):
    with h5py.File(CLONAL/(name+".h5")) as h:
        if "value" in h:
            return h["value"][:].astype(str)
        codes=h["codes"][:];cats=h["categories"][:].astype(str)
        return np.where(codes>=0,cats[np.maximum(codes,0)],"missing")


def chspc(use_rna):
    a=np.load(GROUPS); labels=column("top_level_cell_type")
    accepted=[];meta=[]
    for w in np.unique(a["well"]):
        i=np.flatnonzero(a["well"]==w)
        if len(i)!=3 or set(a["exp"][i]) not in ({"5"},{"6"}) or set(a["media"][i])!={"II"}:
            continue
        order=i[np.argsort(a["time"][i])]
        if not np.array_equal(np.diff(a["time"][order]),[3.,4.]) or a["n"][order[-1]]<2:
            continue
        rows=[a["raw_rows"][a["offsets"][j]:a["offsets"][j+1]] for j in order]
        assert len(set(a["clone"][order]))==1
        accepted.append(rows);meta.append((w,a["exp"][i[0]],a["clone"][i[0]]))
    fam,exp,clones=map(np.array,zip(*meta))
    assert len(set(clones))==len(fam)
    types=np.unique(labels[np.concatenate([rr for three in accepted for rr in three])])
    assert "missing" not in types
    counts=np.array([[np.array([(labels[rr]==k).sum() for k in types]) for rr in three] for three in accepted])
    if use_rna:
        with h5py.File(CLONAL/"cells_with_clone_info.h5ad") as h:
            part=h["X"]
            x=csr_matrix((part["data"][:],part["indices"][:],part["indptr"][:]),shape=part.attrs["shape"])
            axis=h["var/_index"][:].astype(str); panel=pd.read_csv("/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv",sep="\t")
            lut={g:i for i,g in enumerate(axis)}
            idx=np.array([lut[g] for g in panel.gene_symbol if g in lut])
            assert len(idx)>1000 and np.allclose(x.data[:1000],np.round(x.data[:1000]))
        x0=[]
        for rr in accepted:
            z=x[rr[0]]
            lib=np.asarray(z.sum(1)).ravel()
            x0.append(np.log1p(z[:,idx].toarray()*1e4/np.maximum(lib,1)[:,None]).mean(0))
        tag="RNA"
    else:
        x0=[row[0]/row[0].sum() for row in counts];tag="observed-types"
    np.savez_compressed("chspc-"+tag+".npz",n=counts.astype(float),x=np.array(x0),time=[0,72,168],labels=types,
                        block=exp,unit=fam,clone=clones)
    print(tag,len(fam),[(e,int((exp==e).sum())) for e in set(exp)],types,flush=True)


def clades(path):
    z=np.load(path); count=z["n"]
    ok=(count[:,2].sum(1)>=2)&(count[:,1].sum(1)>0)&(count[:,0].sum(1)>0)
    assert "x" in z and "time_hours" in z
    np.savez_compressed("CLADES.npz",n=count[ok].astype(float),x=z["x"][ok],unit=z["unit"][ok],block=z["block"][ok],
                        labels=z["labels"],time=z["time_hours"])
    print("CLADES",len(count),int(ok.sum()),z["time_hours"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="clades":clades(sys.argv[2])
    else:chspc(sys.argv[1]=="RNA")
