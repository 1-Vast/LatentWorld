"""Independently recalculate archived cut forecasts and conditional prediction scores."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from conditional import samples
from memory import CUT, START, load


def verify(root,source):
    checks=[]

    def equal(a,b):
        diff=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        if not np.isfinite(diff) or diff>3e-10:
            raise AssertionError(diff)
        checks.append(diff)

    w=json.loads((root/"ram_stable/weights.json").read_text(encoding="utf-8"))
    with (root/"ram_stable/RESULTS.csv").open(newline="") as file:
        rows=list(csv.DictReader(file))
    for weight in w:
        for dose in (10,1):
            view,day=weight["view"],weight["day"]
            assert day not in weight["training_days"]
            idx=[r for r in rows if r["day"]==day and r["view"]==view and r["dose"]==str(dose)]
            with np.load(root/f"ram_stable/RAM_{view}_{dose}_{day}.npz") as a:
                wells=[k.split("_")[0] for k in a.files if k.endswith("_truth")]
                arms=np.array([int(a[k+"_arm"].item()) for k in wells])
                true=[a[k+"_truth"] for k in wells]
                measured=[a[k+"_cut"] for k in wells]
                swapped=[a[k+"_swap_cut"] for k in wells]
                for z,z1 in zip(measured,swapped):
                    equal(z[:,:2],z1[:,:2])
                    equal(np.mean(z[:,2]),np.mean(z1[:,2]))
                models={r["model"] for r in idx if r["kind"]=="branch"}
                for mod in models:
                    pv=[a[f"{k}_{mod}"] for k in wells]
                    observed=np.stack([y.mean(0) for y in true])
                    delta=observed[arms==1].mean(0)-observed[arms==0].mean(0)
                    mean=np.stack([p.mean(1) for p in pv])
                    forecast=(mean[arms==1].mean(0)+mean[arms==0].mean(0))/2
                    residual=[pred[act]-label for pred,act,label in zip(pv,arms,true)]
                    raw_log=np.stack([np.mean(e**2,axis=0) for e in residual])
                    within=np.stack([np.var(e,axis=0) for e in residual])
                    vals={"branch":(forecast[1]-forecast[0]-delta)**2}
                    for name,field in (("factual",raw_log),("within",within)):
                        vals[name]=(field[arms==0].mean(0)+field[arms==1].mean(0))/2
                    for r in idx:
                        if r["model"]==mod and r["kind"] in vals:
                            equal(vals[r["kind"]][2*int(r["hour"])-1],float(r["mse"]))
                for model in weight["flows"]:
                    # The output state always stores current signal, last signal and slow state.
                    for i,k in enumerate(wells):
                        e=a[f"{k}_{model}_open_cut"][:,0]-measured[i][:,0]
                        ref=[r for r in idx if r["kind"]=="cut" and r["model"]==model
                             and r["well"]==str(a[k+"_well"].item()) and int(r["arm"])==arms[i]]
                        assert len(ref)==1
                        equal(np.mean((e*weight["scale"])**2),float(ref[0]["mse"]))

    with (root/"conditional_final/CONDITIONAL.csv").open(newline="") as f:
        r=list(csv.DictReader(f))
    cases={}
    for tag,index in (("actual",CUT),("before_treatment",CUT-8)):
        for dose in (10,1):
            cases[tag,str(dose)]=samples({v:load(source/f"dose{dose}.npz",v) for v in ("all","A","B")},index)
    for tag,day,dose,name,key in sorted({(r0["period"],r0["day"],r0["dose"],r0["model"],r0["query"])
                                        for r0 in r if r0["query"] in ("next","other_view","joint")}):
        selected=[r0 for r0 in r if (r0["period"],r0["day"],r0["dose"],r0["model"],r0["query"])
                  ==(tag,day,dose,name,key)]
        rows=[r0 for r0 in cases[tag,dose] if r0["day"]==day]
        raw=[]
        with np.load(root/f"conditional_final/{tag}_{day}_{dose}_{key}_{name}.npz") as a:
            for i,d in enumerate(rows):
                equal(a[f"well{i}_id"],d["row"])
                point=a[f"well{i}_prediction"][d["arm"]]
                if key=="joint":
                    truth=np.all(d["future"][:,[2,3]]>float(selected[0]["threshold"]),axis=1)
                    mse=np.mean((point[:,0].clip(0,1)-truth)**2,keepdims=True)
                else:
                    truth=d["future"] if key=="next" else d["b"][:,:1]
                    mse=np.var(point-truth,axis=0)
                raw.append(mse)
        arms=np.array([r0["arm"] for r0 in rows])
        ave=(np.stack(raw)[arms==0].mean(0)+np.stack(raw)[arms==1].mean(0))/2
        for s in selected:
            equal(float(s["mse"]),ave[int(s["hour"])-1])

    with (root/"howard/HOWARD_RESULTS.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            with np.load(root/f"howard/{row['plate']}.npz") as a:
                k=f"{row['model']}_{row['depth']}_{row['arm']}"
                e=a[k+"_prediction"]-a[k+"_truth"]
                col=("absolute_24h","absolute_48h","change_24_to_48h").index(row["score"])
                equal(np.var(e[:,col]),float(row["within_group_mse"]))
    with (root/"optical/OPTICAL_RESULTS.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            with np.load(root/f"optical/{row['date']}.npz") as a:
                residuals=[]
                arm_errors=[]
                for i in range(0,int(row["pairs"])*2,2):
                    truth=[a[f"win{k}_truth"] for k in (i,i+1)]
                    forecast=[a[f"win{k}_{row['model']}"] for k in (i,i+1)]
                    if row["metric"]=="branch":
                        d=(forecast[0][1]-forecast[0][0]+forecast[1][1]-forecast[1][0])/2
                        residuals.append((d-truth[0]+truth[1]).mean(0)**2)
                    else:
                        for k in (0,1):
                            e=forecast[k][1-k]-truth[k]
                            arm_errors.append(np.mean(e**2,axis=0) if row["metric"]=="factual"
                                              else np.var(e,axis=0))
                v=np.mean(residuals if residuals else arm_errors,axis=0)
                equal(v[(2,6,9).index(int(row["minute"]))],float(row["mse"]))
    repeat_delta=0.
    for path in sorted((root/"optical").glob("*.npz")):
        with np.load(path) as a,np.load(root/"optical_refit"/path.name) as b:
            assert a.files==b.files
            for k in a.files:
                repeat_delta=max(repeat_delta,float(np.max(np.abs(a[k]-b[k]))))
                equal(a[k],b[k])
    print(json.dumps(dict(checks=len(checks),max_abs_error=max(checks),
                          optical_refit_max_abs_difference=repeat_delta)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",type=Path)
    p.add_argument("source",type=Path)
    a=p.parse_args()
    verify(a.runs,a.source)
