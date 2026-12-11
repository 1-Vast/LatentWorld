"""Test history beyond current count for actual stop/continue wells in an independent assay."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from conditional import basis
from memory import fit


def records(path):
    with np.load(path,allow_pickle=False) as f:
        rows=[]
        for plate in ("GH1915","GH2003"):
            for dose in (4,5):
                stop=np.flatnonzero((f["plate"]==plate)&(f["n_pulses"]==dose-1))
                cont=np.flatnonzero((f["plate"]==plate)&(f["n_pulses"]==dose))
                assert len(stop)==len(cont)==12
                cuts=np.unique(f["on_h"][cont,dose-1])
                assert len(cuts)==1
                cut=cuts.item()
                for arm,idx in enumerate((stop,cont)):
                    for j in idx:
                        sl=slice(f["offset"][j],f["offset"][j+1])
                        t=f["time_h"][sl]-cut
                        y=np.log1p(f["count"][sl])
                        near=np.flatnonzero(t<0)[-1]
                        x=y[near]
                        assert t[near]>=-6

                        def summary(lo,hi):
                            chosen=(t>=lo)&(t<hi)
                            dt=t[chosen]-np.mean(t[chosen])
                            assert len(dt)>=2
                            return np.mean(y[chosen]), np.sum(dt*y[chosen])/np.sum(dt**2)*24

                        _,short=summary(-24,-6)
                        old,older=summary(-48,-25)
                        future=[np.argmin(np.abs(t-h)) for h in (24,48)]
                        assert np.max(np.abs(t[future]-[24,48]))<=3
                        outcome=np.r_[y[future],y[future][1]-y[future][0]]
                        rows.append(dict(plate=plate,well=str(f["well"][j]),depth=dose,arm=arm,
                                         cut=cut,true_hours=t[future].tolist(),measure=[x,short,old,older],
                                         outcome=outcome))
        return rows


def run(source,out):
    out.mkdir(exist_ok=True,parents=True)
    raw=records(source)
    results=[]
    for target in ("GH1915","GH2003"):
        train=[r for r in raw if r["plate"]!=target]
        test=[r for r in raw if r["plate"]==target]
        x=np.array([r["measure"] for r in train])
        mean=x.mean(0)
        scale=np.maximum(x.std(0),1e-10)
        all_coef={}
        output={}
        for name in ("current","past_level","past_level_slope"):
            for a in (0,1):
                for depth in (4,5):
                    source_rows=[r for r in train if r["arm"]==a and r["depth"]==depth]
                    target_rows=[r for r in test if r["arm"]==a and r["depth"]==depth]

                    def design(rows):
                        f=(np.array([r["measure"] for r in rows])-mean)/scale
                        base=basis(f[:,:2])
                        if name=="current":
                            return base
                        if name=="past_level":
                            return np.column_stack([base,f[:,2]])
                        return np.column_stack([base,f[:,2:]])

                    x,y=design(source_rows),np.stack([r["outcome"] for r in source_rows])
                    coef=fit(x,y,np.full(len(x),1/len(x)))
                    pred=design(target_rows)@coef
                    obs=np.stack([r["outcome"] for r in target_rows])
                    err=pred-obs
                    m=np.mean((err-err.mean(0))**2,axis=0)
                    key=f"{name}_{depth}_{a}"
                    all_coef[key]=coef
                    output[key+"_prediction"]=pred
                    output[key+"_truth"]=obs
                    output[key+"_wells"]=np.array([r["well"] for r in target_rows])
                    for key,e in zip(("absolute_24h","absolute_48h","change_24_to_48h"),m):
                        results.append(dict(plate=target,depth=depth,arm=a,model=name,score=key,
                                            within_group_mse=float(e),wells=len(obs)))
        np.savez_compressed(out/f"{target}.npz",**all_coef,**output)
    with (out/"HOWARD_RESULTS.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    (out/"HOWARD_SUPPORT.json").write_text(json.dumps([
           {k:v for k,v in r.items() if k not in ("outcome","measure")} for r in raw],
           indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    run(args.source,args.out)
