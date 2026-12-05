"""Same frozen assay readout on the four author control compounds; retrospective prespecified pair."""
import json
import sys
import numpy as np
import pyreadr
from experiment import HOME, BASE, AMP, working, dump
from readout import Panel, Fit, stage_reference


def run():
    sys.path.insert(0,str(AMP))
    from data import historical
    with working(AMP):b,tr,te,_=historical()
    tables=pyreadr.read_r(str(BASE/"lcw_midpoint_diagnosis100_20261203/raw/controls.rds"))[None]
    ctr=tables[np.abs(tables.Dose.astype(float)-.1)<1e-6]
    acts=sorted(ctr.Drug.unique())
    repeat=np.stack([ctr[ctr.CellLine==g].set_index("Drug").loc[acts,["Toxicity_Rep1","Toxicity_Rep2"]].values for g in b.ids])
    assert repeat.shape==(13,4,2)
    d=Panel("Busch_controls",b.ids,b.prefix,b.start,b.middle,repeat.mean(2),repeat,acts)
    names=["E2","D13"]
    idx=np.array([list(d.ids).index(n) for n in names]);assert set(idx)<=set(te)
    f=Fit(d,tr);spec=json.loads((HOME/"lock.json").read_text())["selected"]
    x,m,stage=d.start[idx],d.mid[idx],d.stage[idx]
    pp={"shared":stage_reference(f.y,stage,f.stages)}
    for k,l in [("own","readout"),("same_observed","same_observed"),("origin","origin")]:
        pp[k]=f.predict(x,m,stage,spec[l],l)
    pp["swap"]=f.predict(x,x+(m-x)[::-1],stage,spec["readout"],"readout")
    j,k=[acts.index(n) for n in ["Clofarabine","Dasatinib"]]
    sc=pyreadr.read_r(str(BASE/"lcw_switch50_20261203.eNV2CA/panscreen.rds"))[None]
    sc=sc[(np.abs(sc.Dose.astype(float)-.1)<1e-6)&(sc.Treatment=="Vemurafenib")]
    first=[]
    for n in names:
        t=sc[sc.CellLine==n].set_index("Name").Toxicity
        first.append(t[acts[j]]-t[acts[k]])
    dump("author_controls.json",dict(actions=acts,clones=names,first=first,follow=(repeat[idx,j]-repeat[idx,k]).tolist(),
                                    pred={a:(z[:,j]-z[:,k]).tolist() for a,z in pp.items()},training=d.ids[tr].tolist()))
if __name__=="__main__":run()
