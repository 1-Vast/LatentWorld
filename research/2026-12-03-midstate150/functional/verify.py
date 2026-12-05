"""Rebuild forecast scores, decision contrasts and the held labels from measured workbooks."""
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from openpyxl import load_workbook

from data import HOWARD, ORIGIN, Panel
from estimator import Study


def raw_counts(arr):
    rows=list(csv.DictReader(HOWARD.open()))
    meta=json.loads((HOWARD.parent/"samples.json").read_text())
    raw={}
    for name in {m["file"] for r,m in zip(rows,meta) if r["split"]=="external"}:
        cells=iter(load_workbook(HOWARD.parent/"howard/Raw Data"/name,read_only=True,data_only=True).active.values)
        for row in cells:
            if row[1]=="Elapsed":break
        wells=[re.search(r"\(([A-H]\d+)\)$",str(s))[1] for s in row[2:]]
        raw[name]={r[0].isoformat():dict(zip(wells,r[2:])) for r in cells if isinstance(r[0],datetime)}
    errors=[]
    for i,(r,m) in enumerate(zip(rows,meta)):
        if r["split"]!="external":continue
        a,b=[raw[m["file"]][m[k+"_iso"]][m["well"]] for k in ("origin","end")]
        errors.append(np.abs(np.log1p(b)-np.log1p(a)-arr["observed"][i]))
    with zipfile.ZipFile(ORIGIN/"yang.zip") as z:
        f=io.BytesIO(z.read("Data/MCF7_Varied_DoseNum_2wkint.xlsx"))
    table=list(load_workbook(f,read_only=True,data_only=True)["All"].values)
    wells=[re.search(r"\(([A-H]\d+)\)",s)[1] for s in table[0][1:]]
    raw=[r for r in table[1:] if isinstance(r[0],(int,float))]
    t=np.array([r[0]-48.0333 for r in raw])
    o=np.flatnonzero(t<=0)[-1]
    e=np.argmin(np.abs(t-334.05-36))
    for i in arr["Yang_rows"]:
        j=wells.index(arr["well"][i])+1
        dy=np.log1p(raw[e][j])-np.log1p(raw[o][j])
        errors.append(abs(dy-arr["observed"][i]))
    assert len(errors)==132 and max(errors)<1e-10
    return max(errors)


def independent(q,idx,src):
    y,plate,t,a=(src[k][idx] for k in ("observed","plate","window","action"))
    stats=[]
    for p in sorted(set(plate)):
        values=[]
        for w in sorted(set(t[plate==p])):
            g=(plate==p)&(t==w)
            ygap=y[g&(a==1)].mean()-y[g&(a==0)].mean()
            gap=q[g,1].mean()-q[g,0].mean()
            err=np.array([np.mean((q[g&(a==k),k]-y[g&(a==k)])**2) for k in (0,1)])
            correct=np.signbit(ygap)==np.signbit(gap)
            values.append([(gap-ygap)**2,err.mean(),0 if correct else abs(ygap),float(correct)])
        stats.append(np.mean(values,axis=0))
    ce,fe,loss,hit=np.mean(stats,axis=0)
    return dict(contrast_rmse=np.sqrt(ce),factual_rmse=np.sqrt(fe),objective=ce+.15*fe,hit=hit,regret=loss)


def main():
    arr=np.load("predictions.npz")
    raw_err=raw_counts(arr)
    released=json.loads(Path("summary.json").read_text())
    frozen=json.loads(Path("frozen.json").read_text())
    cv=np.load("development-predictions.npz")
    diffs=[]
    cells=0
    for run,row,key in [("world","rounds","trial"),("direct","direct_rounds","score")]:
        for k,y in enumerate(cv[run]):
            scores=independent(y,cv["rows"],arr)
            truth=frozen[row][k][key]
            diffs.extend(abs(float(v)-truth[k]) for k,v in scores.items())
    for panel in ("Howard","Yang"):
        idx=arr[panel+"_rows"]
        swap=arr[panel+"_permutation"]
        assert np.all(swap!=idx[None,:]) and np.all(arr["plate"][swap]==arr["plate"][idx]) and np.all(arr["action"][swap]==arr["action"][idx])
        for name,target in released["tests"][panel]["scores"].items():
            preds=arr[panel+"_"+name]
            if preds.ndim==2:preds=preds[None,:,:]
            values=[independent(yp,idx,arr) for yp in preds]
            diffs.extend(abs(float(np.mean([z[k] for z in values]))-target[k]) for k in values[0])
    assert max(diffs)<1e-10
    arrays=0
    extraction_err=0.
    for file in ("predictions.npz","development-predictions.npz"):
        old=np.load(Path("before_extraction")/file)
        new=np.load(file)
        assert set(old.files)==set(new.files)
        for key in old.files:
            arrays+=1
            if new[key].dtype.kind in "f":
                extraction_err=max(extraction_err,float(np.max(np.abs(new[key]-old[key]))))
            else:assert np.array_equal(old[key],new[key])
    assert extraction_err<1e-10
    p=Panel(); held=np.r_[p.serial,p.yang]
    f=Study(p).fit(frozen["world"],p.dev)
    p.m[held]=np.random.default_rng(11).normal(size=p.m[held].shape)
    p.y[held]+=np.random.default_rng(19).normal(size=len(held))
    alt=Study(p).fit(frozen["world"],p.dev)
    isolation=float(np.abs(f.open[held]-alt.open[held]).max())
    assert isolation==0
    # Additional RNA check uses logged assay menus and source-specific predicted utilities.
    if Path("lung-summary.json").exists():
        records=json.loads(Path("lung-records.json").read_text())
        src=np.load("lung-predictions.npz")
        scores=json.loads(Path("lung-summary.json").read_text())
        bag={}
        for r in records:
            key=f"{r['fold']}_{scores['lines'].index(r['line'])}_{r['menu']}"
            y=src[key+"_labels"]; aids=src[key+"_ids"]
            for name,released_row in r["metrics"].items():
                pvec=src[f"{r['fold']}_{name}"][r['position'],aids]
                gap=(pvec[:,None]-pvec)-(y[:,None]-y)
                rmse=np.sqrt(np.sum(gap**2)/(len(y)*(len(y)-1)))
                select=np.flatnonzero(np.abs(pvec-pvec.max())<=1e-9)
                vals=[rmse,y.max()-y[select].mean(),(abs(y[select]-y.max())<=1e-10).mean()]
                diffs.extend(abs(a-b) for a,b in zip(vals,released_row))
                for kind in ("primary","matched"):
                    if kind=="primary" or "measured" in r["metrics"]:
                        bag.setdefault((kind,name,r['line']),[]).append(vals)
        for kind in ("primary","matched"):
            for name,target in scores[kind].items():
                rows=[np.mean(a,axis=0) for (key,n,_),a in bag.items() if key==kind and n==name]
                diffs.extend(abs(x-target[k]) for x,k in zip(np.mean(rows,axis=0),("contrast_rmse","regret","hit")))
        assert max(diffs)<1e-10
        cells=len(records)
    prior=np.inf
    accepted=0
    for r in frozen["rounds"]:
        assert r["change"]>1e-8 and r["before"]["objective"]<prior+1e-12
        assert r["accepted"]==(r["trial"]["objective"]<r["before"]["objective"]-1e-12)
        accepted+=r["accepted"]
        prior=r["trial"]["objective"] if r["accepted"] else r["before"]["objective"]
    result=dict(wells_from_source=132,raw_max_difference=raw_err,score_checks=len(diffs),
                score_max_difference=max(diffs),feature_extraction_arrays=arrays,
                feature_extraction_max_difference=extraction_err,open_after_external_labels_replaced=isolation,
                unique_source_count=6 if cells else 0,lung_menu_fold_records=cells,
                accepted=accepted,development_comparisons=75,direct_budget=75)
    Path("verification.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":main()
