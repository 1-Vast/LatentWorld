"""Find probability operators observationally equivalent on the actual fitting rows."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from experiment import GROUPS, SEEDS, align, project_fit

root=Path(__file__).resolve().parent


def bounds(h,p,q):
    k=len(q)
    equal=np.vstack([np.kron(np.eye(k),np.ones((1,k))),np.kron(h,np.eye(k))])
    rhs=np.r_[np.ones(k),(h@p).ravel()]
    extremes=[]
    for j in range(k):
        cost=np.zeros_like(p)
        cost[:,j]=q
        lo=linprog(cost.ravel(),A_eq=equal,b_eq=rhs,bounds=(0,1),method="highs")
        hi=linprog(-cost.ravel(),A_eq=equal,b_eq=rhs,bounds=(0,1),method="highs")
        assert lo.success and hi.success
        extremes.append((-hi.fun-lo.fun,j,lo.x.reshape(k,k),hi.x.reshape(k,k)))
    width,j,low,high=max(extremes,key=lambda v:v[0])
    error=max(np.abs(h@v-h@p).max() for v in (low,high))
    assert error<1e-7 and min(low.min(),high.min())>=-1e-8
    return {"rank":int(np.linalg.matrix_rank(h)),"component":j,"width":float(width),
        "low":float((q@low)[j]),"high":float((q@high)[j]),"max_train_effect":float(error)},low,high


def main():
    rows=[];archive={}
    with np.load(root/"fly.npz") as f,np.load(root/"predictions.npz") as orig:
        x,age,lib,a,degree,ages=[f[k] for k in ["x","age","lib","a","degree","ages"]]
        train=[x[(lib=="exp1")&(age==w)] for w in ages[:3]]
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            sample=np.stack([v[rng.choice(len(v),min(map(len,train)),replace=False)] for v in train])
            hist,_=project_fit(sample,seed)
            rh=np.array([hist(v) for v in train])
            av=align(a,sample,degree,"graph_strata",seed)
            ah=np.array([hist(v) for v in av])
            wrong=align(a,sample,degree,"random_strata",seed)
            wh=np.array([hist(v) for v in wrong])
            cases=[("population","population",rh[:-1]),("graph_strata","graph_strata",np.vstack([rh[:-1],ah[:-1]])),
                   ("rna_common","graph_strata",rh[:-1]),("random_common","graph_strata",np.vstack([rh[:-1],wh[:-1]]))]
            for arm,reference,h in cases:
                p=orig[f"op_{seed}_{reference}"]
                for group in GROUPS:
                    q=hist(x[(lib==group)&(age==ages[2])])
                    rec,lo,hi=bounds(h,p,q)
                    rows.append(dict(rec,seed=seed,arm=arm,group=group))
                    tag=f"{seed}_{arm}_{group}"
                    for key,value in {"lo":lo,"hi":hi,"h":h,"q":q,"original":p}.items():
                        archive[f"{tag}_{key}"]=value
    np.savez_compressed(root/"operators.npz",**archive)
    (root/"operator_bounds.json").write_text(json.dumps(rows,indent=2))
    for arm in ["population","rna_common","graph_strata","random_common"]:
        width=[r["width"] for r in rows if r["arm"]==arm]
        print(arm,min(width),max(width),max(r["max_train_effect"] for r in rows if r["arm"]==arm))


if __name__=="__main__":
    main()
