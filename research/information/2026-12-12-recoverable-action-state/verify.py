"""Independently replay frozen states and record functional action sensitivity."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def verify(root):
    recorded=[]

    def equal(x,y):
        diff=float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
        assert np.isfinite(diff) and diff<2e-8, diff
        recorded.append(diff)

    def direct(z,a,b):
        s=0.
        for i,v in enumerate(np.r_[1.,z,float(a),a*z,z[4]*z[0]]):
            s+=v*b[i,0]
        return np.r_[s,z[0],np.exp(-np.array([.25,1/12]))*z[2:4]+
                     (1-np.exp(-np.array([.25,1/12])))*s,
                     np.exp(-np.array([.5,.125]))*z[4:6]+a]

    tests={}
    with (root/"optical/OPTICAL_ORDER.csv").open(newline="") as f:
        optical=list(csv.DictReader(f))
    for path in sorted((root/"optical").glob("*.npz")):
        field,lag=path.stem.rsplit("_",1)
        index=[r for r in optical if r["held"]==field and r["lag"]==lag]
        with np.load(path) as z,np.load(root/"optical_refit"/path.name) as again:
            assert z.files==again.files
            for k in z.files:
                equal(z[k],again[k])
            for name in ("static_rank1","action_rank1"):
                P=z[name]
                equal(P@P,P)
                equal(np.trace(P),1)
            for r in index:
                count=int(r["pairs"])
                name=r["model"]
                all_error=[]
                for j in range(count):
                    p=f"pair{j}_"
                    y=z[p+"true"]
                    fhat=z[p+name+"_forecast"]
                    c=z[p+name+"_cuts"]
                    arms=z[p+"programs"]
                    # Reconstruct two counterfactual model outputs for one fixed sample per origin.
                    for i in (0,1):
                        for arm in (0,1):
                            q=c[i,0]
                            trace=[]
                            for a in arms[arm]:
                                q=direct(q,int(a),z["coef"])
                                trace.append(q[0])
                            equal(trace,fhat[i,arm,0])
                    weighted=(fhat[:,0]-fhat[:,1]).mean((0,1))-(y[0]-y[1]).mean(0)
                    all_error.append(np.mean((weighted[int(lag)+2:]*z["scale"])**2))
                equal(np.mean(all_error),float(r["branch_mse"]))
                tests.setdefault((int(lag),name),[]).append(np.mean(all_error))
    with (root/"functional_final/FUNCTIONAL.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    functional=[]
    for r in rows:
        v,plate,depth,m=[r[k] for k in ("variant","plate","depth","method")]
        with np.load(root/f"functional_final/{v}_{plate}_{depth}.npz") as a:
            p=a[m];y=a["actual"];groups=a["acts"]
            d=p[:,1]-p[:,0]
            branch=np.mean([d[groups==s].mean() for s in (0,1)])
            actual=y[groups==1].mean()-y[groups==0].mean()
            equal(branch,float(r["branch"]))
            equal(actual,float(r["actual_branch"]))
            err=(p[np.arange(len(groups)),groups]-y)**2
            equal(np.sqrt(np.mean([err[groups==s].mean() for s in (0,1)])),float(r["factual_rmse"]))
            baseline=a["prior"]
            move=p-baseline
            common=move.mean(1)
            action=(move-common[:,None])[np.arange(len(groups)),groups]
            with_common=y-baseline[np.arange(len(groups)),groups]-common
            improvement=2*with_common*action-action**2
            equal(improvement,with_common**2-(y-p[np.arange(len(groups)),groups])**2)
            if v=="linear" and m!="same_information_direct":
                equal(move[:,0],move[:,1])
            functional.append(dict(variant=v,plate=plate,depth=depth,method=m,
                                   conditional_gain=float(np.mean([improvement[groups==s].mean()
                                                                  for s in (0,1)]))))
    with (root/"FUNCTIONAL_ATTRIBUTION.csv").open("w",newline="") as file:
        out=csv.DictWriter(file,fieldnames=list(functional[0]))
        out.writeheader();out.writerows(functional)
    with (root/"rna_final/RNA_FUNCTION.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            m=r["model"]
            path="_".join((r["cohort"],r["held"].replace("/","_"),r["side"]))+".npz"
            with np.load(root/"rna_final"/path) as a,np.load(root/"rna_final_refit"/path) as b:
                y=a["truth"];p=a[m+"_pred"]
                equal(p,b[m+"_pred"])
                i,j=np.triu_indices(p.shape[1],1)
                v=(p-y)[1]-(p-y)[0]
                equal(np.mean((v[i]-v[j])**2),float(r["double_mse"]))
                equal(np.mean([r0.max()-r0[np.isclose(y0,y0.max(),rtol=0,atol=1e-12)].mean()
                               for r0,y0 in zip(y,p)]),float(r["regret"]))
    print(json.dumps(dict(checks=len(recorded),max_abs_error=max(recorded))))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",type=Path)
    a=p.parse_args()
    verify(a.runs)
