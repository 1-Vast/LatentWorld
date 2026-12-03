"""Reconstruct dose-matched endpoints from the original two replicates and audit forecasts."""
from pathlib import Path
from collections import defaultdict
import csv,gzip,hashlib,itertools,json,re
import numpy as np
import pyreadr
from sheets import rows
from data import busch,split
from experiment import OUT,dump,digest


def alt(y,p):
    ymax=max(y);winners=np.flatnonzero(abs(p-np.max(p))<=1e-9)
    losses=[];diff=[]
    for a,b in itertools.combinations(range(len(y)),2):
        if abs(p[a]-p[b])<=1e-9:chosen=(y[a]+y[b])/2
        else:chosen=y[a] if p[a]>p[b] else y[b]
        losses.append(max(y[a],y[b])-chosen);diff.append(((p[a]-p[b])-(y[a]-y[b]))**2)
    return dict(regret=ymax-np.mean(y[winners]),hit=float(np.mean(abs(y[winners]-ymax)<=1e-10)),
                pair_regret=float(np.mean(losses)),branch=float(np.sqrt(np.mean(diff))))


def main():
    data=busch();tr,he=split(data)
    lock=json.loads((OUT/"lock.json").read_text())
    truth=json.loads((OUT/"scored_units.json").read_text())
    archive=np.load(OUT/"predictions.npz")
    # Different construction from the pivot tables in the primary loader.
    measured=pyreadr.read_r("raw/follow.rds")[None]
    raw=defaultdict(list);grid=defaultdict(list)
    for r in measured.itertuples():
        if r.CellLine=="Parental":continue
        grid[r.CellLine,r.Name,str(r.Replicate)].append(r.Toxicity)
        if .099<=float(r.Dose)<=.101:raw[r.CellLine,r.Name,str(r.Replicate)].append(r.Toxicity)
    largest=0.;n=0
    for task,store in (("primary",raw),("dose_series",grid)):
        assert all(len(v)==(1 if task=="primary" else 8) for v in store.values())
        for lane,methods in truth[task].items():
            for name,units in methods.items():
                for u,stats in units.items():
                    y=np.array([np.mean([np.mean(store[u,a,k]) for k in ("1","2")]) for a in data.acts])
                    key=f"{task}_{lane}_{u}_0_{name}"
                    assert np.max(abs(y-archive[key+"_truth"]))<1e-10
                    vv=[alt(y,p) for p in archive[key]]
                    for k in stats:
                        largest=max(largest,abs(np.mean([t[k] for t in vv])-stats[k]));n+=1
    assert largest<1e-9
    fr=np.load(OUT/"frozen_baselines.npz")
    for g in tr:assert np.array_equal(fr["exclude_"+str(g)],data.y[tr[tr!=g]].mean(0))
    assert np.array_equal(fr["final"],data.y[tr].mean(0))
    for k,v in lock["baselines"].items():assert digest(fr[k])==v
    for lane,r in lock["lanes"].items():
        best=r[0]["before"]
        assert len(r)==100
        for j,step in enumerate(r,1):
            assert step["round"]==j and step["before"]==best and step["maxchange"]>1e-9
            assert step["accepted"]==(step["proposal"]<best-1e-10)
            if step["accepted"]:best=step["proposal"]
    # Verify RNA identifiers in the submitted GEO metadata against the published supplement.
    names={r[2]:r[1] for r in list(rows("raw/busch_tables.xlsx",2))[2:]}
    with gzip.open("raw/busch_series.gz","rt",encoding="utf-8") as fp:
        titles=next(next(csv.reader([s],delimiter="\t"))[1:] for s in fp if s.startswith("!Sample_title"))
    import pandas as pd
    tab=pd.read_csv("raw/second_tpm.tsv",sep="\t",usecols=[0,1,2])
    verified=0
    for row in tab.itertuples():
        index=int(row.sample.replace("Sample",""))-1
        name=re.sub(r" Biological Replicate \d+$","",titles[index])
        assert row.cell_line==("Parental" if name=="Untreated" else names[name])
        verified+=1
    manifests={}
    for name in ("follow.rds","controls.rds","busch_tables.xlsx","busch_series.gz","busch_counts.gz","primary_tpm.tsv","second_tpm.tsv",
                 "alk_counts.gz","alk_article.pdf","alk_source.zip","busch_source.xml","alk_paper.xml"):
        src=Path("raw")/name;meta=json.loads(src.with_name(name+".receipt").read_text())
        sha=hashlib.sha256(src.read_bytes()).hexdigest()
        assert sha==meta["sha256"] and src.stat().st_size==meta["bytes"]
        manifests[name]=meta
    dump("sources.json",manifests)
    rep=json.loads((OUT/"diagnostics.json").read_text())
    assert all(v["permutations"]==12 for v in rep.values())
    dump("audit.json",dict(original_scores=n,max_metric_difference=largest,geo_v_to_clone=verified,files=len(manifests),
          lock=hashlib.sha256((OUT/"lock.json").read_bytes()).hexdigest(),common_components=len(fr.files),rounds_checked=sum(map(len,lock["lanes"].values()))))
    print(n,largest,verified)

if __name__=="__main__":main()
