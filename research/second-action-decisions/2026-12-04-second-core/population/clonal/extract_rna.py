"""Project author's raw counts onto the formal human RNA panel before averaging by clone and visit."""
import json
import h5py
import numpy as np
from scipy.sparse import csr_matrix,csc_matrix
from prepare import FOLDER,readcol
from pathlib import Path


def main():
    d=np.load("groups.npz"); bag=np.full(int(d["raw_rows"].max())+1,-1)
    bag[d["raw_rows"]]=np.repeat(np.arange(len(d["clone"])),np.diff(d["offsets"]))
    panel=np.loadtxt("/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv",skiprows=1,dtype=str)
    with h5py.File(FOLDER/"cells_with_clone_info.h5ad") as f:
        var=f["var"]; names=readcol(var["_index"]).astype(str)
        vocab=set(names)
        syms=panel[:,1] if sum(x in vocab for x in panel[:,1])>sum(x in vocab for x in panel[:,0]) else panel[:,0]
        pos={n:i for i,n in enumerate(names)}
        inx=[pos[k] for k in syms if k in pos]
        target=[j for j,k in enumerate(syms) if k in pos]
        assert len(inx)>700 and len(set(inx))==len(inx)
        root=f["layers/counts"] if "layers/counts" in f else f["X"]
        typ=root.attrs.get("encoding-type","") if isinstance(root,h5py.Group) else "dense"
        if isinstance(typ,bytes):typ=typ.decode()
        if typ=="csc_matrix":
            shape=tuple(root.attrs["shape"])
            mat=csc_matrix((root["data"][:],root["indices"][:],root["indptr"][:]),shape=shape).tocsr()
        elif typ=="csr_matrix":
            ptr=root["indptr"][:];shape=tuple(root.attrs["shape"])
        elif typ=="dense":shape=root.shape
        else:raise ValueError("Cannot verify RNA matrix storage "+str(typ))
        R=np.zeros((len(d["clone"]),len(inx)));used=0
        for lo in range(0,len(bag),256):
            hi=min(lo+256,len(bag));g=bag[lo:hi];good=g>=0
            if not good.any():continue
            if typ=="csr_matrix":
                l,r=int(ptr[lo]),int(ptr[hi])
                x=csr_matrix((root["data"][l:r],root["indices"][l:r],ptr[lo:hi+1]-l),shape=(hi-lo,shape[1]))
            elif typ=="csc_matrix":x=mat[lo:hi]
            else:x=csr_matrix(root[lo:hi])
            x=x[good];values=x.data
            if not np.allclose(values,np.rint(values),atol=1e-5) or values.min()<0:
                raise ValueError("RNA matrix is not original integer counts")
            sizes=np.asarray(x.sum(1)).ravel();assert (sizes>0).all()
            normalized=np.log1p(x[:,inx].toarray().astype(float)*1e4/sizes[:,None])
            np.add.at(R,g[good],normalized);used+=good.sum()
        R/=d["n"][:,None]
        np.savez_compressed("gene-bags.npz",rna=R.astype("f4"),time=d["time"],clone=d["clone"],
                            ensembl=panel[target,0],symbol=panel[target,1],observed=np.isin(syms,names))
        Path("rna.json").write_text(json.dumps(dict(mapped=len(inx),packed_rna_panel=2048,gene_axis=var["_index"].name,
            count_matrix=root.name,format=typ,assigned_cells=int(used),groups=len(R)),indent=2))


if __name__=="__main__": main()
