"""Frozen association templates transfer bidirectionally between reprogramming studies."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

import forecast as fc

BIDDY=Path("/root/autodl-tmp/lcw_core_transport.bwEjGOBH/biddy")
TAXONOMY={"Failed":0,"dead-end":0,"Others":1,"transition":1,"Reprogrammed":2,"reprogramming":2}


def recode(classes,binary):
    codes=np.array([TAXONOMY[k] for k in classes])
    return np.eye(2)[(codes==2).astype(int)] if binary else np.eye(3)[codes]


def iep_counts():
    with Path("iep.csv").open() as f: r=list(csv.DictReader(f))
    d=defaultdict(Counter)
    e={v["clone_id"] for v in r if v["day"]=="D3" and v["assay"]=="RNA"}
    for t in r:
        if t["day"]=="D21" and t["assay"]=="RNA" and t["clone_id"] in e:
            d[t["clone_id"]][t["cell_type"]]+=1
    cl=["dead-end","transition","reprogramming"]
    return np.array([[v[k] for k in cl] for v in d.values() if sum(v.values())>=2]),cl


def check(source,sc,panels,binary):
    u=source@recode(sc,binary)
    m=u/u.sum(1,keepdims=True)
    scores=defaultdict(list)
    groups=[]
    predicted=[]
    for f in panels:
        d=np.load(f)
        trf=Path(str(f).replace("-pred.npz",".npz"))
        src=np.load(trf)
        g=src["split"]!="test"
        R=recode(d["classes"],binary)
        p=d["p"]@R
        real=R.T@d["y"]@R
        cv=(fc.covariance_model(p,m[:,:,None],.25,.2,False))
        local_m=src["y"][g]@R
        local=fc.covariance_model(p,local_m[:,:,None],.25,.2,False)
        preds={"overseas templates":cv,"matched local templates":local,
               "independent":p[:,:,None]*p[:,None,:],
               "local DM":R.T@d["uniform share"]@R,"local IPF":R.T@d["balanced empirical pairs"]@R,
               "RNA direct joint":R.T@d["RNA direct joint"]@R}
        for k,v in preds.items():
            scores[k].append(fc.loss(real,v))
        groups.extend(d["group"].tolist())
        predicted.append(cv)
    assert len(set(groups))==len(groups)
    scores={k:np.concatenate(v) for k,v in scores.items()}
    B=np.random.default_rng(713).integers(len(groups),size=(10000,len(groups)))
    delta={}
    for k,v in scores.items():
        d=scores["overseas templates"]-v
        delta[k]=[float(d.mean()),*np.quantile(d[B].mean(1),[.025,.975]).tolist()]
    return {"n":len(groups),"sources":len(source),"NLL":{k:float(v.mean()) for k,v in scores.items()},"external_minus":delta},dict(group=np.array(groups),q=np.concatenate(predicted))


def main():
    out={}
    iep,classes=iep_counts()
    for day in (9,12):
        panels=sorted((BIDDY/f"d{day}-testing").glob("*-pred.npz"))
        assert len(panels)==5
        for mode in (False,True):
            key=f"iEP_to_Biddy{day}_{2 if mode else 3}"
            out[key],arr=check(iep,classes,panels,mode)
            np.savez_compressed(key+".npz",**arr)
    r=np.load(BIDDY/"day12-day28-D0.npz")
    m=r["y"]
    valid=m.sum(1)>=2
    for name in ("r1","r2"):
        fp=Path("reprogramming")/("iEP-hold-"+name+"-pred.npz")
        if not fp.exists():continue
        for mode in (False,True):
            key=f"Biddy12_to_iEP{name}_{2 if mode else 3}"
            out[key],arr=check(m[valid],["Failed","Others","Reprogrammed"],[fp],mode)
            np.savez_compressed(key+".npz",**arr)
    Path("transfer-scores.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
