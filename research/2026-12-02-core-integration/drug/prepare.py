"""Build a genuinely disjoint well/control and drug split from original sci-Plex single cells."""
import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]


def code(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],"big")


def split(s):
    k=code(s)%10
    return "train" if k<6 else ("val" if k<8 else "test")


def main():
    old=np.load(RESEARCH/"2026-12-02-staged-world/drug/panel.npz")
    names=old["genes"]
    labels,drugs,chem=old["labels"],old["drug"],old["chemicals"]
    fp=np.stack([old["fp"][np.flatnonzero(chem==k).item()] for k in drugs])
    controls=np.array(["/".join(x[:4]) for x in labels])
    held=np.array([split("control:"+k) for k in controls])
    # Allocate the four measured A549 time-course blocks by physical plates,
    # before scoring models. Harvests use separate physical wells at each time.
    paired=set()
    from collections import defaultdict
    lookup=defaultdict(list)
    for i,row in enumerate(labels): lookup[tuple(row[:6])].append(i)
    for rep,early,late,role in [('rep1','plate10','plate50','train'),('rep1','plate9','plate49','val'),
                                ('rep2','plate33','plate51','train'),('rep2','plate34','plate52','test')]:
        block=(labels[:,0]=='A549') & (labels[:,1]==rep)
        held[block & np.isin(labels[:,2],[early,late])]=role
        for i in np.flatnonzero(block & (labels[:,2]==early)):
            row=labels[i]
            late_rows=lookup.get(('A549',rep,late,'72.0',*row[4:6]))
            if late_rows: paired.update([i,*late_rows])
    eligible=np.array([s==split("fingerprint:"+v.tobytes().hex()) for s,v in zip(held,fp)])
    if sorted(set(held[eligible]))!=["test","train","val"]:raise ValueError("missing cohort")
    rows=np.concatenate([sorted(np.flatnonzero(eligible&(held==s)),key=lambda i:(i not in paired,code("/".join(labels[i]))))
                         [:max(160,80+len(paired & set(np.flatnonzero(eligible&(held==s)))))] for s in ("train","val","test")])
    labels,drugs,fp,controls,held=[v[rows] for v in (labels,drugs,fp,controls,held)]
    raw=RESEARCH.parent/"datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad"
    with h5py.File(raw) as f:
        def cat(k):
            g=f[k]
            return pd.Categorical.from_codes(g["codes"][:],g["categories"].asstr()[:])
        axis=np.asarray(cat("var/ensembl_id"),dtype=str)
        cols=[np.flatnonzero(axis==g).item() for g in names]
        fields=["cell_line","replicate","plate","time","perturbation","dose","well"]
        obs=pd.DataFrame({k:cat("obs/"+k) for k in fields if k not in ("dose","time")})
        obs["time"]=f["obs/time"][:];obs["dose"]=f["obs/dose_value"][:]
        def key(row):
            return (*row[:3],float(row[3]),row[4],float(row[5]),row[6])
        wells=obs.groupby(fields,observed=True).indices
        vehicle=obs[(obs.perturbation=="control")&(obs.dose==0)]
        ctl={k:vehicle.index.to_numpy()[v] for k,v in vehicle.groupby(fields[:4],observed=True).indices.items()}
        def picked(search,k):
            pool=search[k]
            return np.sort(np.random.default_rng(code(str(k))).choice(pool,10,replace=False))
        sid=np.stack([picked(ctl,key(row)[:4]) for row in labels])
        tid=np.stack([picked(wells,key(row)) for row in labels])
        used=np.unique(np.concatenate([sid.ravel(),tid.ravel()]))
        arr=np.empty((len(used),len(names)),np.float32)
        ptr=f["X/indptr"][:];ix=f["X/indices"];counts=f["X/data"]
        for start in np.unique(used//2048)*2048:
            end=min(len(ptr)-1,start+2048)
            i,j=used.searchsorted([start,end])
            lo,hi=ptr[[start,end]]
            mat=csr_matrix((counts[lo:hi],ix[lo:hi],ptr[start:end+1]-lo),shape=(end-start,len(axis)))[used[i:j]-start]
            arr[i:j]=np.log1p(mat[:,cols].toarray()*1e4/np.asarray(mat.sum(1)).reshape(-1,1))
    def cloud(k,ids):
        return {k+"_x":arr[np.searchsorted(used,ids)],k+"_observed":np.ones((len(ids),len(names)),bool),
                k+"_valid":np.ones(ids.shape,bool)}
    a=dict(**cloud("source",sid),**cloud("target",tid),feature_names=names,species="human",
           observation_unit="cell",expression_unit="log1p_normalized",normalization_target_sum=np.float32(10000),
           source_kind="contemporaneous_control",endpoint_label="RNA",dose_unit="uM",action_version="sciplex-morgan128-v1",
           protocol="cold_condition",split=held,group_id=np.char.add("sciplex/",controls),source_id=np.char.add("sciplex/vehicle/",controls),
           target_id=np.array(["sciplex/"+"/".join(r) for r in labels]),condition_id=drugs,family_id=drugs,background_id=labels[:,0],
           intensity=labels[:,5].astype("f4")/1000,active=np.ones(len(held),bool),action_fp_x=fp.astype("f4"),
           action_fp_mask=np.ones(fp.shape,bool),action_fp_names=np.array([f"bit{i}" for i in range(fp.shape[1])]),
           event=np.ones(len(held),int),elapsed_hours=labels[:,3].astype("f4"))
    a.update(source_dataset_id=np.full(len(rows),'sci-Plex3'),target_dataset_id=np.full(len(rows),'sci-Plex3'),
             source_sample_id=a['source_id'],target_sample_id=a['target_id'],control_id=a['source_id'])
    np.savez_compressed(HERE/"wells.tmp.npz",**a)
    (HERE/"wells.tmp.npz").replace(HERE/"wells.npz")
    np.savez_compressed(HERE/"raw-indices.npz",sources=sid,targets=tid,old_rows=rows)
    print({s:(int(sum(held==s)),len(set(drugs[held==s])),len(set(controls[held==s]))) for s in set(held)})


if __name__=="__main__":
    main()
