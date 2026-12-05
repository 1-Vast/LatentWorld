"""Assemble unbalanced donor time courses using the official 2048-feature catalog."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path("/root/autodl-tmp")
VOC=ROOT/"lcw_corpora_20261204/catalog/genes.tsv"

def temporal():
    d=np.load(ROOT/"lcw_corpora_20261204/large/temporal/edges.npz")
    ids=d["trajectory_id"];st=d["source_time_hours"];dh=d["elapsed_hours"]
    ii=np.where(d["source_dataset_id"]=="Cuomo")[0]
    keep=d["source_observed"][ii].all(0)&d["target_observed"][ii].all(0)
    xs,ys=d["source_x"],d["target_x"]; sv,tv=d["source_valid"],d["target_valid"]
    clk=[0,24,48,72];out=[];groups=[];don=[];role=[];uid=[]
    for item in sorted(set(ids[ii])):
        loc=ii[ids[ii]==item]
        obs={st[t]:xs[t,sv[t]][:,keep].mean(0) for t in loc}
        obs.update({st[t]+dh[t]:ys[t,tv[t]][:,keep].mean(0) for t in loc})
        out.append([obs.get(t,np.full(sum(keep),np.nan)) for t in clk])
        groups.append(d["group_id"][loc[0]]);don.append(d["source_canonical_donor_id"][loc[0]])
        role.append(d["split"][loc[0]]);uid.append(item)
    return np.array(out),np.array(uid),np.array(groups),np.array(don),np.array(role),np.array(clk),d["feature_names"][keep]


def subset(counts):
    panel=pd.read_csv(VOC,sep="\t")
    counts=counts.groupby(counts.index.str.split(".").str[0],sort=False).sum()
    lib=counts.sum()
    idx=[g for g in panel.gene_id if g in counts.index]
    assert np.all(lib>0) and len(idx)>1300
    return np.log1p(counts.loc[idx].divide(lib)*1e6),np.array(idx)


def tcell():
    meta=pd.read_csv("meta.gz",sep="\t")
    raw=next(p for p in [Path("www-counts.gz"),Path("counts.gz")] if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()=="42b08f3fa46dc26a66f04cfe63453b7e50015e1244448936c6d84cbd7d0a1ae4")
    ct=pd.read_csv(raw,sep="\t",index_col=0)
    x,genes=subset(ct)
    times=np.array([0,2,4,8,12,24,48,72])
    out=[]; groups=[]; ids=[];roles=[]
    for (g,arm),frame in meta.groupby(["Donor_ID","Replicate"]):
        if not str(arm) in ("A","B"):continue
        keys=frame.groupby("Time_point").ExpressionMatrix_SampleID.apply(list)
        assert all(len(k)==1 and k[0] in x.columns for k in keys)
        out.append([x[keys[t][0]].to_numpy() if t in keys else np.full(len(genes),np.nan) for t in times])
        ids.append(g+"/"+str(arm));groups.append(g);roles.append(str(arm))
    return np.array(out),np.array(ids),np.array(groups),np.array(groups),np.array(roles),times,genes


def heart():
    source=ROOT/"lcw_horizon10_20261203/source/counts.txt.gz"
    x,genes=subset(pd.read_csv(source,sep=r"\s+",index_col=0))
    cols={tuple(v.split("_")):v for v in x.columns}
    gs=sorted({g for g,_ in cols});times=np.array(sorted({int(t) for _,t in cols}))
    out=np.array([[x[cols[g,str(t)]].to_numpy() if (g,str(t)) in cols else np.full(len(genes),np.nan)
                   for t in times] for g in gs])
    return out,np.array(gs),np.array(gs),np.array(gs),np.array(["A"]*len(gs)),times*24,genes


if __name__=="__main__":
    meta={}
    for n,fn in [("heart",heart),("Cuomo",temporal),("tcell",tcell)]:
        arr,ids,groups,don,roles,clock,genes=fn()
        np.savez_compressed(n+".npz",data=arr,ids=ids,groups=groups,don=don,roles=roles,times=clock,genes=genes)
        meta[n]={"times":clock.tolist(),"ids":len(ids),"donors":len(set(don)),"features":len(genes),
                 "present_by_day":np.isfinite(arr[:,:,0]).sum(0).tolist(),"roles":dict(Counter(roles))}
        if n=="tcell":meta[n]["B_times"]={k:clock[np.isfinite(arr[i,:,0])].tolist() for i,k in enumerate(ids) if roles[i]=="B"}
        print(n,meta[n],flush=True)
        Path("admission.json").write_text(json.dumps(meta,indent=2))
