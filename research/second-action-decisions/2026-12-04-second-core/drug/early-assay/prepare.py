"""Connect distinct early and late wells, retaining the source and clock of each assay."""
from collections import defaultdict
from pathlib import Path
from datetime import datetime
import hashlib
import json
import re
import zipfile
import numpy as np
import pandas as pd
import openpyxl

CULT=Path("/root/autodl-tmp/lcw_culture30_20261203.n3DUWt")
def h(z):return hashlib.sha256(str(z).encode()).hexdigest()
def minutely(t,z,begin,early,late,maxgap):
    # Last available scan at the early deadline. Later held data are only scored.
    t=np.asarray(t);z=np.asarray(z,dtype=float)
    valid=np.isfinite(t)&np.isfinite(z)
    b=np.flatnonzero(valid & (t<=begin+.001)); e=np.flatnonzero(valid&(t<=early+.001))
    if not len(b) or not len(e):return
    bi=b[-1];ei=e[-1];li=np.where(valid)[0][np.argmin(abs(t[valid]-late))]
    if early-t[ei]>maxgap or abs(t[li]-late)>maxgap or begin-t[bi]>maxgap:return
    vals=z[[bi,ei,li]]
    if min(vals)<0 or vals[0]<=0 or min(t[[ei,li]]-t[bi])<=0:return
    a,b=np.log((vals[1:]+.5)/(vals[0]+.5))
    return dict(start=float(np.log(vals[0]+.5)),x=float(a*(early-begin)/(t[ei]-t[bi])),
                y=float(b*(late-begin)/(t[li]-t[bi])),ti=float(t[bi]),te=float(t[ei]),tl=float(t[li]))


def hts():
    with zipfile.ZipFile(next(Path("raw").glob("Data File S2*.zip"))) as z:
        assert z.testzip() is None;t=pd.read_csv(z.open("hts007.csv"))
    raw=[];groups=["cell.line","upid","well","drug1","drug1.conc"]
    for (line,plate,well,action,dose),f in t.groupby(groups):
        f=f.sort_values("time");s=minutely(f.time,f["cell.count"],float(f.time.min()),
            float(f.time.min())+24,float(f.time.min())+96,10)
        if s is not None:raw.append(dict(line=line,plate=plate,well=well,action=action,dose=dose,**s))
    df=pd.DataFrame(raw);control=df[df.action=="control"].groupby("plate")[["x","y"]].median()
    for m in ("x","y"):df[m]=df.plate.map(control[m])-df[m]
    records=[]
    for (line,a,dose),f in df[df.action!="control"].groupby(["line","action","dose"]):
        if len(f)!=2 or len(f.plate.unique())!=2:continue
        f=f.sort_values("plate").to_dict("records")
        for i in range(2):
            p,v=f[i],f[1-i]
            records.append(dict(data="HTS007",unit="MCF10A" if line.startswith("MCF10A-") else line,
                line=line,batch=p["plate"],menu=f"{line}|{i}|{dose}",action=a,dose=np.log10(dose),h=24,T=96,
                x=p["x"],y=v["y"],origin=p["start"],earlywell=p["plate"]+"/"+p["well"],
                latewell=v["plate"]+"/"+v["well"],earlyclock=p["te"],lateclock=v["tl"]))
    return records,dict(raw_rows=len(t),raw_wells=t["uid"].nunique(),eligible_wells=len(df),plates=df.plate.nunique())


def paired(rows,name,hours,end):
    # Rotate each early assay well once per arm; use all remaining same-arm wells
    # as the independent late mean within that culture, with no target well as input.
    groups=defaultdict(lambda:defaultdict(list))
    for r in rows:groups[r["line"],r["plate"],r["decision"]][r["action"]].append(r)
    ret=[]
    for (line,plate,decision),arms in groups.items():
        if len(arms)<2:continue
        series={a:sorted(z,key=lambda k:h(k["well"])) for a,z in arms.items()}
        count=min(len(q) for q in series.values())
        if count<2:continue
        for i in range(count):
            for a,q in series.items():
                w=q[i];late=[v for j,v in enumerate(q) if i!=j]
                assert w["well"] not in {v["well"] for v in late}
                ret.append(dict(data=name,unit=line,line=line,batch=plate,menu=f"{plate}|{decision}|{i}",
                    action=a,dose=0.,h=hours,T=end,x=-w["x"],y=-np.mean([v["y"] for v in late]),
                    origin=w["start"],earlywell=plate+"/"+w["well"],
                    latewell=",".join(plate+"/"+v["well"] for v in late),
                    earlyclock=w["te"],lateclock=np.mean([v["tl"] for v in late])))
    return ret


def howard():
    records=pd.read_csv(CULT/"rows.csv")
    samples=json.loads((CULT/"samples.json").read_text());assert len(records)==len(samples)
    parts=defaultdict(list)
    for r,v in zip(records.to_dict("records"),samples):
        assert r["well"]==v["well"] and r["hour"]==v["decision"]
        parts[v["file"]].append((r,v))
    rows=[]
    for fname,items in parts.items():
        book=openpyxl.load_workbook(CULT/"howard"/"Raw Data"/fname,read_only=True,data_only=True)
        tab=list(book.active.values)
        header=next(t for t in tab if t[1] and any(re.search(r"\([A-H][0-9]+\)$",str(s)) for s in t))
        cols={re.search(r"\(([A-H][0-9]+)\)$",str(s))[1]:i for i,s in enumerate(header) if re.search(r"\(([A-H][0-9]+)\)$",str(s))}
        values=[t for t in tab if isinstance(t[0],datetime)]
        for r,v in items:
            tt=np.array([(t[0]-datetime.fromisoformat(v["origin_iso"])).total_seconds()/3600+r["t0"] for t in values])
            well=r["well"];d=r["hour"]; y=[t[cols[well]] for t in values]
            s=minutely(tt,y,d,d+12,d+36,10)
            if s is not None:rows.append(dict(line=r["line"],plate=r["plate"],decision=d,
                action="redose" if r["a"] else "off",well=well,**s))
    return paired(rows,"Howard",12,36),dict(unique_wells=len({(k["plate"],k["well"]) for k in rows}),source_rows=len(rows))


def pc9():
    source=next((CULT/"supp_tables").glob("*/6D_*"));tab=list(openpyxl.load_workbook(source,read_only=True,data_only=True).active.values)
    targets=["Osi ctd.","Osi 9d","Osi→Cdc25i","Osi→Osi/Cdc25i"];f=[q for q in tab[3:] if isinstance(q[2],int)]
    t=np.array([q[2] for q in f]);rows=[]
    for a in targets:
        for i in range(3):
            j=tab[1].index(a)+i;well=tab[2][j]
            s=minutely(t,[q[j] for q in f],216,240,360,12)
            if s is not None:rows.append(dict(line="PC9",plate="PC9-6D",decision=216,action=a,well=well,**s))
    assert len(rows)==12
    return paired(rows,"PC9",24,144),dict(unique_wells=12,nominal_decision_h=216,matching_source=source.name)


if __name__=="__main__":
    rows=[];meta={}
    for n,fn in (("HTS007",hts),("Howard",howard),("PC9",pc9)):
        a,q=fn();rows.extend(a);meta[n]=q
    d=pd.DataFrame(rows)
    for (name,menu),m in d.groupby(["data","menu"]):
        assert not set(m.earlywell).intersection(set(",".join(m.latewell).split(",")))
    d.to_csv("early-wells.csv",index=False)
    for k,v in meta.items():
        df=d[d.data==k];v.update(rows=len(df),menus=df.menu.nunique(),units=df.unit.nunique(),arms=df.action.nunique(),
            early_scan=[df.earlyclock.min(),df.earlyclock.max()],late_scan=[df.lateclock.min(),df.lateclock.max()])
    Path("data-audit.json").write_text(json.dumps(meta,indent=2,default=lambda x:x.item()))
