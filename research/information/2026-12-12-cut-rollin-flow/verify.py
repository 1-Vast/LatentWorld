"""Replay all saved cuts and verify the product model's reduced height state."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from fit import Route, one_step


def uniformize(q):
    rate = np.max(-q.diagonal())
    eye = np.eye(len(q))
    if rate == 0:
        return eye
    term = np.exp(-rate)*eye
    total = term.copy()
    transition = eye+q/rate
    for i in range(1,150):
        term = (term@transition)*rate/i
        total += term
    return total


def verify(root,old):
    checks=[]

    def equal(a,b):
        error=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        if error>5e-9:
            raise AssertionError(error)
        checks.append(error)

    first = Route(np.array([.03,.46,.35,.16]),np.array([.18,.10,.08,.64]),(0,),1.)
    mass,velocity,weight,_ = one_step([first])
    equal(mass.sum(1),1)
    equal(velocity.sum(1),0)
    # Arc integrates to the regularized endpoint displacement, not synthetic cell labels.
    equal(weight@velocity,.9999*(first.target-first.start))
    with (root/"final/RESULTS.csv").open(newline="") as handle:
        for record in csv.DictReader(handle):
            key="_".join(record[k] for k in ("dataset","unit","test","loss","variant"))
            with np.load(root/f"final/{key}.npz") as f:
                q=f["generator"]
                kernels=np.stack([uniformize(m) for m in q])
                equal(q.sum(-1),0)
                assert np.all(kernels >= -1e-13)
                equal(kernels.sum(-1),1)
                for g,k in zip(q,kernels):
                    h=uniformize(g/2)
                    equal(h@h,k)
                cut=f[record["mode"]+"_cut"]
                equal(cut.sum(),1)
                y=f[record["mode"]+"_future"]
                n=y.shape[1]
                expected=np.stack([[cut@np.linalg.matrix_power(m,h) for h in range(1,n+1)]
                                   for m in kernels])
                equal(y,expected)
                error=(y-f["true"])@f["reader"]
                equal((error**2).mean(),float(record["arm_level"]))
                diff=(error[1]-error[0])
                equal((diff**2).mean(),float(record["branch"]))
                equal((diff[-1]**2).mean(),float(record["branch_last"]))
                if n>2:
                    equal((diff[2:]**2).mean(),float(record["branch_held_horizon"]))
    # Quotient of the frozen product kernel is exact for all original height reads.
    aggregate=np.eye(4)[np.arange(8)//2]
    for day in ("1","2","3"):
        with np.load(old/f"erk_{day}_10_open_K3.npz") as m:
            p=m["kernels"]
        reduced=(p@aggregate)[:,::2]
        equal(p@aggregate,aggregate@reduced)
        for actions in product((0,1),repeat=4):
            left=np.eye(8)
            right=np.eye(4)
            for a in actions:
                left=left@p[a]
                right=right@reduced[a]
            equal(left@aggregate,aggregate@right)
    with (root/"gate_final/GATE_RESULTS.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            with np.load(root/f"gate_final/gate_{row['day']}_{row['dose']}.npz") as f:
                key=row["method"]+"_"+row["context"]
                k=f[key+"_kernels"]
                z=f[key+"_cut"]
                y=f[key+"_prediction"]
                equal(k.sum(-1),1)
                equal(z.sum(),1)
                equal(y,np.stack([[z@np.linalg.matrix_power(p,h) for h in (1,2,3,4)] for p in k]))
                height_error=(z-f["observed_cut"])@aggregate
                equal(np.mean(height_error**2),float(row["cut_mse"]))
                if row["method"]=="write_slope" and row["context"]=="forecast_only":
                    equal(y@aggregate,f["skip_reference_kernel_prediction"]@aggregate)
    with (root/"rna/RNA_RESULTS.csv").open(newline="") as handle:
        rows=list(csv.DictReader(handle))
    donors=list(dict.fromkeys(row["donor"] for row in rows))
    by_model={}
    for row in rows:
        with np.load(root/f"rna/RNA_{donors.index(row['donor']):02}.npz") as f:
            pred=f[row["model"]+"_prediction"]
            error=pred-f["actual"]
            equal(np.mean(error**2,axis=1),[float(row["D7_mse"]),float(row["D9_mse"])])
            by_model.setdefault(row["model"],[]).append(error)
            if row["model"].endswith("_open"):
                key=row["model"].removesuffix("_open")
                rate=f[key+"_rate"]
                cut=f[key+"_cache"]
                equal(f["origin"]*np.exp(-2*rate),cut)
                y=f["stage"]+(cut*np.exp(-np.array([[4],[6]])*rate))@f["readout"]
                equal(y,pred)
    for name,errors in by_model.items():
        e=np.stack(errors)
        summary=np.mean((e-e.mean(0))**2,axis=2)
        equal(summary,[[float(r["D7_centered_mse"]),float(r["D9_centered_mse"])]
                       for r in rows if r["model"]==name])
    print(json.dumps({"checks":len(checks),"max_absolute_error":max(checks)}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",type=Path)
    parser.add_argument("old_erk",type=Path)
    a=parser.parse_args()
    verify(a.runs,a.old_erk)
