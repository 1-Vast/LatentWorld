"""Recover measured expression, vehicle backgrounds and functional screens from the same public release."""
from pathlib import Path
import io
import json
import sys
import zipfile
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csr_matrix

sys.path.append("/root/autodl-tmp/lcw_menu50_20261203.uE2PHH/deps")
import rdata

src=Path("/root/autodl-tmp/datatset/MIX-Seq/10298696.zip")
genes=pd.read_csv("/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv",sep="\t").gene_id.tolist()
with zipfile.ZipFile(src) as archive:
    features=rdata.read_rds(io.BytesIO(archive.read("all_CL_features.rds")))
    sheets=pd.read_excel(io.BytesIO(archive.read("Supplementary Tables.xlsx")),sheet_name=None,header=None)
    for k,v in sheets.items():
        v.to_csv("metadata-"+k.replace("/","_")+".tsv",sep="\t",header=False,index=False)
    names=[Path(k).stem for k in archive.namelist() if k.endswith("_expt10.zip") or
           (k.endswith(("_expt1.zip","_expt3.zip")) and "24hr" in k)]
    bags={}; counts={};spec={}
    for name in names:
        with zipfile.ZipFile(io.BytesIO(archive.read(name+".zip"))) as member:
            def read(k):return member.open(name+"/"+k)
            obs=pd.read_csv(read("classifications.csv")).set_index("barcode")
            var=pd.read_csv(read("genes.tsv"),sep="\t",header=None)
            cell=pd.read_csv(read("barcodes.tsv"),sep="\t",header=None)[0]
            obs=obs.loc[cell];assert obs.index.is_unique
            ii=var[0].astype(str).str.split(".").str[0]
            lut=dict(zip(ii,np.arange(len(ii))))
            unique=set(ii[~ii.duplicated(keep=False)])
            used=[g for g in genes if g in unique]
            assert len(used)>1500 and (not spec or spec["genes"]==used)
            spec["genes"]=used
            x=mmread(read("matrix.mtx")).tocsr()
            assert x.shape==(len(var),len(obs))
            lib=np.asarray(x.sum(0)).ravel()
            good=(obs.cell_quality=="normal").to_numpy()&(lib>0)&obs.singlet_ID.notna().to_numpy()
            groups,c=np.unique(obs.singlet_ID.to_numpy()[good].astype(str),return_inverse=True)
            group=csr_matrix((np.ones(len(c)),(np.flatnonzero(good),c)),shape=(len(obs),len(groups)))
            rr=(x[[lut[g] for g in used]]@group).toarray().T
            sizes=np.bincount(c);den=lib@group
            vals=np.log1p(1e4*rr/np.array(den)[:,None])
            bags[name]=dict(zip(groups,vals));counts[name]=dict(zip(groups,sizes.tolist()))
            print(name,len(c),len(groups),len(used),flush=True)
    for exp in ("expt10","expt1","expt3"):
        pick=[k for k in bags if k.endswith(exp)]
        vehicle=next(k for k in pick if k.startswith("DMSO"))
        acts=sorted(k for k in pick if k!=vehicle)
        lines=sorted(g for g in bags[vehicle] if counts[vehicle][g]>=10)
        size=(len(lines),len(acts))
        z=np.full((*size,len(used)),np.nan,dtype=np.float32)
        scores={k:np.full(size,np.nan) for k in ("PRISM_AUC","GDSC_AUC","sens")}
        for j,m in enumerate(acts):
            df=features[m].dropna(subset=["CCLE_ID"]).set_index("CCLE_ID")
            assert df.index.is_unique
            for i,s in enumerate(lines):
                if counts[m].get(s,0)>=5:z[i,j]=bags[m][s]
                if s not in df.index:continue
                for k,val in scores.items():
                    if k in df:val[i,j]=df.at[s,k]
        np.savez_compressed(exp+".npz",x=np.stack([bags[vehicle][s] for s in lines]),y=z,
                            units=lines,actions=acts,genes=used,**scores)
        spec[exp]=dict(lines=len(lines),actions=acts,expression=np.isfinite(z[:,:,0]).sum(0).tolist(),
                       functional={k:np.isfinite(t).sum(0).tolist() for k,t in scores.items()})
    keep={k:v for k,v in spec.items() if k!="genes"};keep["gene_count"]=len(used)
    Path("mix-admission.json").write_text(json.dumps(keep,indent=2))
