"""Evaluate the published single-cell PDAC molecular-gradient summaries before raw-count fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np


def table():
    result = {}
    rows = ET.parse("article.xml").find(".//table-wrap[@id='Tab4']").findall(".//tbody/tr")
    for row in rows:
        batch, patient, text = ["".join(t.itertext()) for t in row.findall("td")]
        # A typographic en dash separates the quartiles, while the typographic minus gives a sign.
        nums = re.findall(r"-?\d+\.\d+|-?\d+",text.replace("−","-").replace("–"," "))
        median, q1, q3 = map(float,nums)
        assert q1 <= median <= q3 and patient not in result
        result[patient] = (batch,median, q3-q1)
    return result


def fit(devfile):
    source=table()
    contracts=json.loads((devfile.parent/"cohorts.json").read_text())
    dev=np.load(devfile)
    old=dev["pats"].astype(str).tolist()
    train=[p for p in old if p in source]
    test=[p for p in contracts["all_functional_ids"] if p not in old and p in source]
    assert set(train).isdisjoint(test)
    tr=np.asarray([source[p][1:] for p in train])
    te=np.asarray([source[p][1:] for p in test])
    label=dev["y"][:,[old.index(p) for p in train]]
    center=np.nanmean(label,axis=1)
    pred={"common":np.repeat(center[None],len(test),axis=0)}
    for tag,cols,swap in (("median",(0,),False),("median and spread",(0,1),False),("swapped spread",(0,1),True)):
        a=tr[:,cols];q=te[:,cols]
        if swap:
            q=np.repeat(q,len(train),axis=0)
            q[:,1]=np.tile(tr[:,1],len(test))
        mean,sd=a.mean(axis=0),np.maximum(a.std(axis=0),1.e-8)
        a,q=(a-mean)/sd,(q-mean)/sd
        target=np.nan_to_num((label-center[:,None]).transpose(1,0,2,3)).reshape(len(train),-1)
        w=np.linalg.solve(a.T@a+len(a)*np.eye(len(cols)),a.T@target)
        y=center+(q@w).reshape(-1,*center.shape)
        if swap:
            y=y.reshape(len(test),len(train),*center.shape).mean(axis=1)
        pred[tag]=y
    np.savez_compressed("program-locked.npz",patients=test,**pred)
    meta={"source_sha256":hashlib.sha256(Path("article.xml").read_bytes()).hexdigest(),
          "development":train,"test":test,"published_values":{p:source[p] for p in train+test},
          "locked_sha256":hashlib.sha256(Path("program-locked.npz").read_bytes()).hexdigest()}
    Path("program-locked.json").write_text(json.dumps(meta,indent=2))


def score(path):
    meta=json.loads(Path("program-locked.json").read_text())
    assert meta["locked_sha256"]==hashlib.sha256(Path("program-locked.npz").read_bytes()).hexdigest()
    y=np.load(path);z=np.load("program-locked.npz");out={}
    ids=y["pats"].astype(str).tolist()
    for method in [n for n in z.files if n!="patients"]:
        out[method]={}
        for endpoint in (0,1):
            per=[]
            for i,p in enumerate(meta["test"]):
                actual=y["y"][endpoint,ids.index(p)].T
                forecast=z[method][i,endpoint].T
                values=[]
                for t,f in zip(actual,forecast):
                    if not np.isfinite(t).all():
                        continue
                    chosen=(f>=f.max()-1.e-12)
                    values.append(float(t.max()-t[chosen].mean()))
                if values:
                    per.append(dict(patient=p,regret=np.mean(values),menus=len(values)))
            out[method][("SBliss","ECGain")[endpoint]]={"patient_results":per,"mean_regret":np.mean([t["regret"] for t in per])}
    Path("program-scores.json").write_text(json.dumps(out,indent=2))
    print({m:[v[k]["mean_regret"] for k in ("SBliss","ECGain")] for m,v in out.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("step",choices=("fit","score"));parser.add_argument("source",type=Path)
    args=parser.parse_args(); (fit if args.step=="fit" else score)(args.source)
