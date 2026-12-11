"""Align source RNA, end-of-first-stage RNA and post-second-action functional labels."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import numpy as np
import pandas as pd
import pyreadr


def busch():
    raw=Path("raw")
    screen=pyreadr.read_r(str(raw/"follow.rds"))[None].copy()
    screen["Dose"]=pd.to_numeric(screen.Dose)
    groups=screen[["CellLine","Treatment"]].drop_duplicates().set_index("CellLine").Treatment.to_dict()
    ids=sorted(set(groups)-{"Parental"})
    acts=sorted(screen.Name.unique())
    assert len(ids)==13 and len(acts)==20
    def cube(table):
        return np.stack([table[table.CellLine==i].pivot(index="Name",columns="Replicate",values="Toxicity").loc[acts,["1","2"]].values for i in ids])
    focus=screen[abs(screen.Dose-.1)<=.001]
    y=cube(focus)
    means=screen.groupby(["Name","CellLine","Replicate"],as_index=False).Toxicity.mean()
    area=cube(means)
    assert y.shape==(13,20,2) and np.isfinite(y).all() and np.isfinite(area).all()
    frames=[pd.read_csv(raw/f,sep="\t") for f in ("primary_tpm.tsv","second_tpm.tsv")]
    genes=sorted(set(frames[0].columns[3:])&set(frames[1].columns[3:]))
    # Assign parental RNA only by published run, never by future phenotype within the run.
    parental=[]; reps={}; baselines={}; meta={}
    for frame in frames:
        p=frame[frame.cell_line.isin(["Naive","Parental"])]
        parent=np.log2(1+p[genes].to_numpy(float)).mean(0)
        parental.append(parent)
        for u in ids:
            sub=frame[frame.cell_line==u]
            if len(sub):
                assert u not in reps
                reps[u]=np.log2(1+sub[genes].to_numpy(float))-parent
                baselines[u]=parent;meta[u]=sub["sample"].astype(str).tolist()
    assert set(reps)==set(ids)
    valid=np.isfinite(np.vstack([*parental,*reps.values()])).all(0)
    parents=np.array(parental)[:,valid]
    s=np.tile(parents.mean(0),(len(ids),1))
    reps=[reps[u][:,valid] for u in ids]
    d=np.array([v.mean(0) for v in reps])
    return SimpleNamespace(ids=ids,acts=acts,protocol=np.array([groups[u] for u in ids]),s=s,delta=d,reps=reps,
        genes=np.array(genes)[valid],y=y.mean(-1),repy=y,area=area.mean(-1),area_rep=area,
        samples=meta,run_parent=np.array([baselines[u][valid] for u in ids]),source="Busch")


def split(data):
    order=lambda i:hashlib.sha256(("midpoint100|"+data.ids[i]).encode()).digest()
    held=[]
    for name,n in (("Vemurafenib",3),("DabTram",2)):
        candidates=np.flatnonzero(data.protocol==name)
        held.extend(sorted(candidates,key=order)[:n])
    return np.setdiff1d(np.arange(len(data.ids)),held),np.array(sorted(held))
