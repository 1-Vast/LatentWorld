"""Swap only the origin-time information of the frozen A1 open and full-dimensional ridge."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np


def arrays(archive,path):
    with np.load(io.BytesIO(archive.extractfile(path).read()),allow_pickle=False) as z:
        return dict(z)


def rmse(p,y):
    return float(np.sqrt(np.mean((p-y)**2,axis=1)).mean())


def paired_interval(row,clusters):
    ix=np.random.default_rng(37751).integers(0,len(clusters),size=(10000,len(clusters)))
    n=np.array([len(c) for c in clusters])
    v=np.array([sum(row[k] for k in c) for c in clusters])
    return np.quantile(v[ix].sum(1)/n[ix].sum(1),[.025,.975]).tolist()


def evaluate(old,models,coverage,output):
    old_scores=json.load(models.extractfile("results/scores.json"))
    raw={}
    report={}
    checks=0
    replay_error=0.
    for panel in ("cuomo","muscle_strict"):
        folds={}
        rows={}
        unit=old_scores[panel]
        for name in unit["folds"]:
            key=panel+"/"+name
            model=arrays(models,"results/"+key+"/maps.npz")
            frozen=arrays(models,"results/"+key+"/held.npz")
            native=arrays(old,"runs/"+key+"/native.npz")
            q=arrays(old,"runs/"+key+"/test.npz")
            lock=json.load(old.extractfile("runs/"+key+"/freeze.json"))
            times=native["times"]
            s0=np.flatnonzero(np.isin(times+24,times)&np.isin(times+48,times))
            assert np.array_equal(s0,np.arange(len(times)-2))
            x,qstage,y=q["x0"],q["stage"],q["y"]
            np.testing.assert_array_equal(times[qstage],q["start_hours"])
            ref=native["reference"]
            ca=native["clock_reference"][s0]
            err=(((x[:,None]-ca)/native["clock_scale"])**2).mean(-1)
            soft=np.exp(-(err-err.min(1,keepdims=True))/(2*native["temperature"]))
            soft/=soft.sum(1,keepdims=True)
            uniform=np.full(soft.shape,1/len(s0))
            constant=np.zeros_like(soft)
            constant[:,0]=1
            counts=np.ones(len(s0),dtype=int)
            if panel=="cuomo":
                counts=np.sum([coverage[traj] for traj in lock["roles"]["train"]],axis=0)
                for traj in np.unique(q["ids"]):
                    assert np.array_equal(np.flatnonzero(coverage[traj]),qstage[q["ids"]==traj])
            weights=dict(recorded_day=np.eye(len(s0))[qstage],rna=soft,legal_uniform=uniform,
                         train_schedule=np.broadcast_to(counts/counts.sum(),soft.shape),
                         fixed_first=constant)
            # Each hypothesis keeps its state along the entire 48-hour trajectory.
            paths={"open":[],"ridge":[]}
            for j,s in enumerate(s0):
                a=x-ref[s]
                mid=a @ model["open_first"][j]
                paths["open"].append(ref[s+2]+mid @ model["open_second"][j])
                paths["ridge"].append(ref[s+2]+a @ native["ridge_map"])
            tag=key.replace("/","__")+"__"
            for k in ("ids","donors","stage","start_hours","x0","y"):
                raw[tag+k]=q[k]
            methods={}
            for info,p in weights.items():
                raw[tag+"p_"+info]=p
                methods[info]={}
                for route,arr in paths.items():
                    z=np.einsum("ns,sng->ng",p,np.stack(arr))
                    raw[tag+route+"_"+info]=z
                    methods[info][route]=rmse(z,y)
                    if info=="rna":
                        error=float(np.max(np.abs(z-frozen[route])))
                        replay_error=max(error,replay_error)
                        checks+=len(z)
            folds[name]=methods
            rows[name]=dict(n=len(x),training_stage_counts=counts.tolist(),legal_hours=times[s0].tolist(),
                            origin_classification=float(np.mean(soft.argmax(1)==qstage)))
        avg={i:{r:float(np.mean([f[i][r] for f in folds.values()])) for r in ("open","ridge")}
             for i in next(iter(folds.values()))}
        contrast={}
        for route in ("open","ridge"):
            for base in ("legal_uniform","train_schedule","recorded_day","fixed_first"):
                change={k:f["rna"][route]-f[base][route] for k,f in folds.items()}
                contrast[route+"_rna_minus_"+base]=dict(mean=float(np.mean(list(change.values()))),
                    wins=sum(v < -1e-12 for v in change.values()),interval=paired_interval(change,unit["clusters"]))
        for info in avg:
            change={k:f[info]["open"]-f[info]["ridge"] for k,f in folds.items()}
            contrast[info+"_open_minus_ridge"]=dict(mean=float(np.mean(list(change.values()))),
                wins=sum(v < -1e-12 for v in change.values()),interval=paired_interval(change,unit["clusters"]))
        report[panel]=dict(average=avg,contrasts=contrast,folds=folds,metadata=rows,clusters=unit["clusters"])
    assert replay_error<1e-12
    np.savez_compressed(output/"forecasts.npz",**raw)
    receipt=dict(replay_comparisons=checks,max_frozen_rna_difference=replay_error,
                 forecast_sha256=hashlib.sha256((output/"forecasts.npz").read_bytes()).hexdigest())
    (output/"scores.json").write_text(json.dumps(dict(studies=report,verification=receipt),indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path)
    parser.add_argument("a1",type=Path)
    parser.add_argument("coverage",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    with args.coverage.open(encoding="utf-8-sig",newline="") as f:
        coverage={}
        for row in csv.DictReader(f,delimiter="\t"):
            c=[int(row["plates_"+str(h)+"h"]) for h in (0,24,48,72)]
            coverage[row["trajectory"]]=[c[k]==2 and c[k+1]==2 and c[k+2]>=1 for k in (0,1)]
    args.out.mkdir(parents=True,exist_ok=True)
    with tarfile.open(args.parent) as old,tarfile.open(args.a1) as new:
        evaluate(old,new,coverage,args.out)
