"""Read the original sci-Plex raw sparse matrix, project its measured human genes onto the formal panel, preserve every well."""
from pathlib import Path
from collections import Counter
import json
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,coo_matrix

def cat(g):
    ix=g["codes"][:];v=g["categories"].asstr()[:]
    return np.where(ix<0,"",v[np.maximum(0,ix)])

def main():
    raw=Path("/root/autodl-tmp/datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad")
    formal=pd.read_csv("/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv",sep="\t")
    with h5py.File(raw) as f:
        genes=cat(f["var/ensembl_id"]);gcount=Counter(genes);lut={g:i for i,g in enumerate(genes) if gcount[g]==1}
        pp=np.array([lut.get(g,-1) for g in formal.gene_id]);mask=pp>=0
        raw2panel=np.full(len(genes),-1);raw2panel[pp[mask]]=np.where(mask)[0]
        L=pd.DataFrame({k:cat(f["obs/"+k]) for k in ("cell_line","replicate","plate","perturbation","well")})
        L["hours"]=f["obs/time"][:];L["nM"]=f["obs/dose_value"][:]
        assert cat(f["obs/dose_unit"])[0]=="nM"
        cols=["cell_line","replicate","plate","hours","perturbation","nM","well"]
        groups=L.groupby(cols,dropna=False,sort=True).ngroup().to_numpy()
        labels=L.assign(group=groups).drop_duplicates(subset="group").sort_values("group")[cols]
        nwell=len(labels);total=np.zeros((nwell,2048));n=np.bincount(groups,minlength=nwell)
        x=f["X"];ptr=x["indptr"][:];shape=x.attrs["shape"]
        for lo in range(0,len(groups),4096):
            hi=min(lo+4096,len(groups));ll,rr=int(ptr[lo]),int(ptr[hi])
            mat=csr_matrix((x["data"][ll:rr],x["indices"][ll:rr],ptr[lo:hi+1]-ll),shape=(hi-lo,shape[1]))
            if np.min(mat.data)<0 or not np.allclose(mat.data,np.rint(mat.data)):raise ValueError("Invalid integer RNA counts")
            library=np.array(mat.sum(1,dtype=float)).ravel();assert np.all(library>0)
            v=mat.tocoo();cols_m=raw2panel[v.col];ok=cols_m>=0
            vv=np.log1p(1e4*v.data[ok]/library[v.row[ok]])
            agg=coo_matrix((vv,(groups[lo:hi][v.row[ok]],cols_m[ok])),shape=total.shape).tocsr().tocoo()
            total[agg.row,agg.col]+=agg.data
            if lo%81920==0:print(lo,flush=True)
    avg=total/n[:,None]
    control=labels.perturbation.eq("control").to_numpy()&labels.nM.eq(0).to_numpy()
    daykey=labels[["cell_line","replicate","plate","hours"]].astype(str).agg("|".join,axis=1).to_numpy()
    ctl=np.unique(daykey[control]);ctlidx={k:i for i,k in enumerate(ctl)}
    sid=np.array([ctlidx.get(g,-1) for g in daykey])
    sources=np.stack([total[control&(daykey==g)].sum(0)/n[control&(daykey==g)].sum() for g in ctl])
    refn=np.array([n[control&(daykey==g)].sum() for g in ctl])
    fn=Path("sci-wells-2048.npz")
    with open(str(fn)+".part","wb") as out:
        np.savez_compressed(out,mean=avg.astype("f4"),source=sources.astype("f4"),source_id=sid,source_cells=refn,
            is_control=control,labels=labels.astype(str).to_numpy(dtype=str),fields=cols,n=n,row_to_well=groups.astype("i4"),
            genes=formal.gene_id.to_numpy(str),symbols=formal.gene_symbol.to_numpy(str),observed=mask,raw_column=pp,source_keys=ctl.astype(str))
    Path(str(fn)+".part").replace(fn)
    info=dict(raw=str(raw),vocabulary=2048,unique_ensembl_columns=int(mask.sum()),cells=len(groups),wells=nwell,
        independent_carrier_groups=len(ctl),matched_wells=int(np.sum(sid>=0)),labels=cols,
        expression="mean of per-cell log1p(10000*count/full original library); observed mask False for genes with missing/nonunique original Ensembl ID")
    Path("sci-wells-2048.json").write_text(json.dumps(info,indent=2));print(info)

if __name__=="__main__":main()
