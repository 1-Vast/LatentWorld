"""Add the FANTOM5 hASC cohort to the four GEO series, reranking the shared symbols."""
import gzip
import hashlib
import json
import re
from urllib.parse import unquote
import numpy as np
import pandas as pd
from build_human_adipogenesis import DATA, OUT, TIMES

p = DATA/"hg19.gene_phase1and2combined_counts.osc.txt.gz"
with gzip.open(p,"rt") as f:
    header = next(line.rstrip("\n").split("\t") for line in f if not line.startswith("#"))
cols, records = [header[0]], []
for col in header:
    title = unquote(col)
    match = re.fullmatch(r"counts.mesenchymal stem cells \(adipose derived\), adipogenic induction, (00hr00min|day01|day02), biol_rep([123])\.(CNhs\d+)\.(\d+-\w+)", title)
    if match:
        cols.append(col)
        hour = {"00hr00min":0,"day01":24,"day02":48}[match[1]]
        records.append(dict(study="FANTOM5_hASC",gsm=match[3],title=title,source="human subcutaneous adipose-derived stem cells",column=col,hour=hour,
                            replicate=int(match[2]),cell_source="human adipose stromal cell",replicate_type="independently differentiated and processed wells",
                            url="https://fantom.gsc.riken.jp/5/sstar/FF:"+match[4]))
meta = pd.DataFrame(records).sort_values(["hour","replicate"])
assert meta.groupby("hour").size().to_dict()=={0:3,24:3,48:3}
counts = pd.read_csv(p,sep="\t",comment="#",usecols=cols,index_col=header[0])
assert counts.index.is_unique
cage = np.log2(1+counts.divide(counts.sum(),axis=1)*1e6)
source = DATA/"human_adipogenesis.npz"
with np.load(source,allow_pickle=False) as z:
    genes,idx,idx2 = np.intersect1d(z["genes"],cage.index.astype(str),return_indices=True)
    ids = np.r_[z["ids"],np.asarray(["FANTOM5_hASC"])]
    native = np.r_[z["rep_native"][:,:,:,idx],np.full((1,3,6,len(genes)),np.nan,dtype=np.float32)]
for t,h in enumerate(TIMES):
    native[-1,t,:3] = cage.loc[genes,meta.loc[meta.hour==h,"column"]].T
rep = np.full_like(native, np.nan)
for i,t,k in zip(*np.where(np.isfinite(native[:,:,:,0]))):
    v=native[i,t,k]
    assert np.isfinite(v).all()
    rep[i,t,k]=(pd.Series(v).rank(method="average")-1)/(len(v)-1)
target=DATA/"human_adipogenesis_fantom.npz"
np.savez_compressed(target,ids=ids,groups=ids,genes=genes.astype(str),times=TIMES,rep=rep,x=np.nanmean(rep,axis=2),rep_native=native,x_native=np.nanmean(native,axis=2))
meta=pd.concat([pd.read_csv(OUT/"human_adipogenesis_samples.tsv",sep="\t"),meta],ignore_index=True)
meta.to_csv(OUT/"human_adipogenesis_fantom_samples.tsv",sep="\t",index=False)
with np.load(target,allow_pickle=False) as z:
    n=np.isfinite(z["rep"][:,:,:,0]).sum(axis=2)
    assert n.tolist()==[[2,1,2],[3,3,3],[6,3,3],[4,4,4],[3,3,3]]
    assert len(meta)==n.sum() and np.array_equal(np.nanmean(z["rep"],axis=2),z["x"])
    audit=dict(shape=list(z["rep"].shape),profile_count=len(meta),replicate_count=n.tolist(),groups=ids.tolist(),
               sha256={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in (p,source,target)})
(OUT/"human_adipogenesis_fantom_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
print(target,rep.shape,len(meta))
