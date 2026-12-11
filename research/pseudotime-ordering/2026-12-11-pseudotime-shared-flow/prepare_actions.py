"""Prepare the registered LARRY Experiment 3 marker panel on the authorized server."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.io import mmread

MARKERS="""Kit Cd34 Ly6a Procr Hlf Mecom Gata2 Lmo2 Runx1 Tal1 Cd48 Cd44
Mpo Elane Prtn3 Ctsg S100a8 S100a9 Ly6g Csf3r Ltf Retnlg
Lyz2 Csf1r Adgre1 Fcgr3 Itgam Spi1 Irf8 Cebpa Cebpe Ccr2
Klf1 Gata1 Gypa Alas2 Tfrc Hbb-bs Hba-a1 Hba-a2 Epor
Pf4 Itga2b Ppbp Vwf Mpl Gp9 Fli1
Gata3 Cd3d Cd79a Ms4a1 Il7r Cd74 H2-Aa Itgax Flt3 Siglech
Mcpt8 Cpa3 Ms4a2 Hdc Mki67 Top2a Pcna Hist1h4c
Actb B2m Rplp0 Gapdh Hprt Ubc""".split()
TYPES=("Undifferentiated","Mo","Neu","Er","Other")
ARMS=("G-csf","M-csf")


def main(source,out):
    receipt=json.loads((source/"larry-source.json").read_text())
    files=source/"larry-source"
    for name,q in receipt.items():
        target=files/name
        assert target.stat().st_size==q["bytes"]
        h=sha256()
        with target.open("rb") as f:
            for block in iter(lambda:f.read(4*1024**2),b""):
                h.update(block)
        assert h.hexdigest()==q["sha256"],name
    meta=pd.read_csv(files/"metadata.txt.gz",sep="\t",compression="gzip")
    with gzip.open(files/"clone_matrix.mtx.gz","rb") as f:
        clones=mmread(f).tocsc()
    unique=np.diff(clones.indptr)==1
    codes=np.full(len(meta),-1,dtype=int)
    assert len(meta)==clones.shape[1]
    codes[unique]=clones.indices[clones.indptr[:-1][unique]]
    t=meta["Time point"].to_numpy()
    arm=meta["Cytokine condition"].to_numpy()
    phase=np.full(len(t),-1,dtype=int)
    phase[t==2]=0
    for a,label in enumerate(ARMS):
        for j,day in enumerate((4,6)):
            phase[(t==day)&(arm==label)]=1+2*a+j
    selected=(phase>=0)&unique
    rows=np.full(len(meta),-1,dtype=int)
    rows[selected]=np.arange(selected.sum())
    with gzip.open(files/"gene_names.txt.gz","rt") as f:
        gene=np.array(f.read().splitlines())
    columns=np.full(len(gene),-1,dtype=int)
    keep=np.isin(np.char.lower(gene),[x.lower() for x in MARKERS])
    assert keep.sum()==70
    columns[keep]=np.arange(keep.sum())
    x=np.zeros((selected.sum(),keep.sum()),dtype=np.float32)
    with gzip.open(files/"normed_counts.mtx.gz","rb") as f:
        line=f.readline()
        while line.startswith(b"%"):
            line=f.readline()
        dims=tuple(map(int,line.split()))
        assert dims[:2]==(len(meta),len(gene))
        count=0
        for block in pd.read_csv(f,sep=" ",header=None,names=("i","j","v"),
                                 dtype={"i":"int32","j":"int32","v":"float32"},chunksize=900000):
            r=rows[block.i.to_numpy()-1]
            c=columns[block.j.to_numpy()-1]
            use=(r>=0)&(c>=0)
            x[r[use],c[use]]=np.log1p(block.v.to_numpy()[use])
            count+=len(block)
        assert count==dims[2]
    fate=np.array([TYPES.index(x) if x in TYPES else 4 for x in meta["Cell type annotation"].to_numpy()[selected]])
    np.savez_compressed(out,x=x,gene=gene[keep],clone=codes[selected],phase=phase[selected],fate=fate)


if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:]))
