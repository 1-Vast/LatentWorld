"""Audit actual composition errors and the best reachable result at fixed midpoint occupancy."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.linalg import block_diag


def audit(path,ref):
    q=np.load(path)
    rows={}
    for tag in sorted({k.split("/")[0] for k in q if not k.startswith("Q/")}):
        clock=int(tag); middle=q[tag+"/middle_age"];n,K,shape=middle.shape
        step=(24 if "Cuomo" in path.name else 528 if "Jerber" in path.name else 96)
        mat=torch.linalg.matrix_exp(torch.from_numpy(q["Q/residence"])*step).numpy().reshape(K*shape,K,shape).sum(-1)
        pred=middle.reshape(n,-1)@mat; gold=q[tag+"/truth"];groups=q[tag+"/group"]
        error=np.max(abs(pred-q[tag+"/RNA age chain"]))
        by={}
        A=block_diag(*[np.ones((1,shape)) for _ in range(K)])
        for i,(p,y,g) in enumerate(zip(middle,gold,groups)):
            w=p.ravel();m=p.sum(1)
            fun=lambda v: np.mean((v@mat-y)**2)
            grad=lambda v: 2/K*mat@(v@mat-y)
            res=minimize(fun,w,jac=grad,method="SLSQP",bounds=[(0,1)]*len(w),
                         constraints=[dict(type="eq",fun=lambda v:A@v-m,jac=lambda v:A)],
                         options=dict(maxiter=400,ftol=1e-12))
            if not res.success and np.max(abs(A@res.x-m))>1e-6:raise ValueError(res.message)
            # Linear minimization over the product of simplexes certifies a lower bound.
            gradient=grad(res.x).reshape(K,shape)
            gap=float(grad(res.x)@res.x-m@gradient.min(1))
            cand=fun(res.x)
            d_loss=np.mean((q[tag+"/full direct"][i]-y)**2)
            item=dict(own=fun(w),oracle=cand,lower=max(0.,cand-gap),direct=d_loss,
                      cannot_beat_direct=float(cand-gap>=d_loss+1e-8),gap=gap)
            by.setdefault(str(g),[]).append(item)
        rows[tag]=dict(per_group=by,independent_exp_max_difference=float(error))
    return rows


def main():
    bench=json.loads(Path("residence.json").read_text())
    results={};mx=score_err=maxgap=0.;total=0
    for panel in ("Cuomo","Jerber","CD34"):
        files=sorted(p for p in Path(".").glob("residence-"+panel+"-*.npz") if "-markers" not in p.stem)
        camp={}; panel_err=0.
        for path in files:
            extraction=audit(path,bench[panel])
            for t,row in extraction.items():
                mx=max(mx,row["independent_exp_max_difference"])
                for g,records in row["per_group"].items(): camp.setdefault(g,[]).extend(records)
        summary={}
        for key in ("own","oracle","lower","direct","cannot_beat_direct"):
            v=float(np.mean([np.mean([r[key] for r in rr]) for rr in camp.values()]))
            summary[key]=v if key=="cannot_beat_direct" else v**.5
        n=sum(map(len,camp.values()))
        summary["held_records"]=n;summary["individual_unreachable"]=int(sum(r["cannot_beat_direct"] for rr in camp.values() for r in rr))
        local_gap=max(r["gap"] for rr in camp.values() for r in rr);maxgap=max(maxgap,local_gap)
        rowmax=abs(bench[panel]["scores"]["RNA age chain"]["rmse"]-summary["own"])
        score_err=max(score_err,rowmax);results[panel]=summary;total+=n
    assert maxgap<1e-5 and mx<1e-8 and score_err<1e-8
    Path("residence-audit.json").write_text(json.dumps(dict(panels=results,independent_matrix_exponential_max_difference=mx,
         raw_case_score_max_difference=score_err,worst_optimization_gap=maxgap,held_windows=total),indent=2))
    print(results)


if __name__=="__main__":main()
