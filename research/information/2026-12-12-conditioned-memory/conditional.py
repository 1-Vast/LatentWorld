"""Measure incremental history value beyond continuous, redundant cut measurements."""

import argparse
import csv
from pathlib import Path

import numpy as np

from memory import CUT, DAYS, fit, load


def current(x,index):
    return np.column_stack([x[:,index],x[:,index]-x[:,index-1]])


def older(x,index):
    # The two recent blocks used in current() never enter these features.
    recent=x[:,index-3:index-1].mean(1)
    remote=x[:,index-7:index-5].mean(1)
    return np.column_stack([recent,(recent-remote)/2])


def basis(c):
    x,s=c.T
    return np.column_stack([np.ones(len(x)),x,s,x*x,x*s,s*s,x**3,s**3])


def forms(a,b,h):
    ac=basis(a)
    bridge=np.column_stack([ac,b,b[:,0]*b[:,0],b[:,1]*b[:,1]])
    return {
        "view_A":ac,
        "view_A_past_level":np.column_stack([ac,h[:,0]]),
        "view_A_older":np.column_stack([ac,h]),
        "view_A_B":bridge,
        "view_A_B_past_level":np.column_stack([bridge,h[:,0]]),
        "view_A_B_older":np.column_stack([bridge,h]),
    }


def samples(panel,index):
    a,b,full=(panel[k] for k in ("A","B","all"))
    rows=[]
    for r,s,f in zip(a,b,full):
        assert (r["day"],r["well"],r["arm"])==(f["day"],f["well"],f["arm"])
        z,ai,bi=np.intersect1d(r["row"],s["row"],return_indices=True)
        z,zi,fi=np.intersect1d(z,f["row"],return_indices=True)
        x,rid,bid=f["x"][fi],r["x"][ai[zi]],s["x"][bi[zi]]
        # Last fully post-window 0.5 h block in each anchored hour.
        future=x[:,[index+t for t in (2,4,6,8)]]
        rows.append(dict(day=r["day"],well=r["well"],arm=r["arm"],row=z,
                         a=current(rid,index),b=current(bid,index),h=older(x,index),
                         future=future))
    return rows


def center(train):
    out={}
    for name in ("a","b","h"):
        x=np.concatenate([r[name] for r in train])
        out[name]=(x.mean(0),np.maximum(x.std(0),1e-10))
    return out


def scaled(row,scales):
    return [(row[k]-u)/s for k,(u,s) in scales.items()]


def combine(train,name,scales,arm,ykey):
    matched=[r for r in train if r["arm"]==arm]
    days={r["day"] for r in matched}
    if ykey=="next":
        y=np.concatenate([r["future"] for r in matched])
    elif ykey=="other_view":
        y=np.concatenate([r["b"][:,:1] for r in matched])
    else:
        assert ykey=="joint"
        y=np.concatenate([r["joint"][:,None] for r in matched])
    x=np.concatenate([forms(*scaled(r,scales))[name] for r in matched])
    w=np.concatenate([np.full(len(r["row"]),1/(len(days)*sum(s["day"]==r["day"] for s in matched)*len(r["row"])))
                      for r in matched])
    return fit(x,y,w)


def prepare_common(row,scales,arm):
    a,b,h=scaled(row,scales)
    core=forms(a,b,h)["view_A_B"]
    return np.column_stack([(1-arm)*core,arm*core,h])


def common_model(train,scales,ykey):
    matrices=[]
    outcomes=[]
    weights=[]
    for row in train:
        a=row["arm"]
        same=[r for r in train if r["arm"]==a]
        dates={r["day"] for r in same}
        count=sum(r["day"]==row["day"] for r in same)
        matrices.append(prepare_common(row,scales,a))
        outcomes.append(row["future"] if ykey=="next" else row["joint"][:,None])
        weights.append(np.full(len(row["row"]),1/(len(dates)*count*len(row["row"]))))
    return fit(np.concatenate(matrices),np.concatenate(outcomes),np.concatenate(weights))


def judge(rows,pred,ykey):
    errors=[]
    for j,r in enumerate(rows):
        actual={"next":r["future"],"joint":r["joint"][:,None],"other_view":r["b"][:,:1]}[ykey]
        mod=pred[j][r["arm"]]
        if ykey=="joint":
            mod=np.clip(mod,0,1)
        error=mod-actual
        if ykey=="joint":
            centered=np.mean(error**2,axis=0)
        else:
            centered=np.mean((error-error.mean(0))**2,axis=0)
        errors.append((r["arm"],centered))
    return np.stack([np.mean([mse for a,mse in errors if a==arm],axis=0) for arm in (0,1)])


def run(source,out):
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    for period,idx in (("actual",CUT),("before_treatment",CUT-8)):
        panels={d:samples({v:load(source/f"dose{d}.npz",v) for v in ("A","B","all")},idx) for d in (10,1)}
        for day in DAYS:
            train=[r for r in panels[10] if r["day"]!=day]
            scales=center(train)
            threshold=np.median(np.concatenate([r["future"][:,1] for r in train]))
            for pool in panels.values():
                for row in pool:
                    row["joint"]=np.all(row["future"][:,[2,3]]>threshold,axis=1).astype(float)
            menu=tuple(forms(*scaled(train[0],scales)))+("view_A_B_older_common",)
            for key in ("next","joint","other_view"):
                for name in menu:
                    if key=="other_view" and "_B" in name:
                        continue
                    if name.endswith("_common"):
                        common=common_model(train,scales,key)
                        arms=[common,common]
                    else:
                        arms=[combine(train,name,scales,a,key) for a in (0,1)]
                    for dose,pool in panels.items():
                        test=[r for r in pool if r["day"]==day]
                        if name.endswith("_common"):
                            pred=[np.stack([prepare_common(r,scales,a)@common for a in (0,1)]) for r in test]
                        else:
                            pred=[np.stack([forms(*scaled(r,scales))[name]@v for v in arms]) for r in test]
                        result=judge(test,pred,key)
                        for i,v in enumerate(result.mean(0),1):
                            records.append(dict(period=period,day=day,dose=dose,query=key,hour=i,
                                                model=name,mse=float(v),threshold=threshold))
                            if key=="next":
                                for arm in (0,1):
                                    records.append(dict(period=period,day=day,dose=dose,query=f"{key}_arm{arm}",
                                                        hour=i,model=name,mse=float(result[arm,i-1]),
                                                        threshold=threshold))
                        if key=="next":
                            # Factual-branch check on a shared, equal-arm mixture of cut histories.
                            act=np.array([r["arm"] for r in test])
                            pmean=np.stack([r.mean(1) for r in pred])
                            y=np.stack([r["future"].mean(0) for r in test])
                            forecast=np.mean([pmean[act==a].mean(0) for a in (0,1)],axis=0)
                            measured=y[act==1].mean(0)-y[act==0].mean(0)
                            for i,v in enumerate((forecast[1]-forecast[0]-measured)**2,1):
                                records.append(dict(period=period,day=day,dose=dose,query="group_branch",
                                                    hour=i,model=name,mse=float(v),threshold=threshold))
                        arrays={f"well{i}_prediction":z for i,z in enumerate(pred)}
                        arrays.update({f"well{i}_id":r["row"] for i,r in enumerate(test)})
                        arrays.update({f"arm{i}_weights":v for i,v in enumerate(arms)})
                        np.savez_compressed(out/f"{period}_{day}_{dose}_{key}_{name}.npz",**arrays)
    with (out/"CONDITIONAL.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("source",type=Path)
    a.add_argument("output",type=Path)
    p=a.parse_args()
    run(p.source,p.output)
