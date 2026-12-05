"""Thirty prospective development decisions with disjoint IRIS test prefix pairs."""
import argparse
import hashlib
import json
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from study import Fold, read
from operators import interaction, ridge_coef
from branch_transition import BranchTransition


# mix endpoint/branch common, amplitude, native gain, output direction, rank,
# added branch regression, state-coordinate masking, training support; blend with incumbent.
SPECS = [
 ((0,1,1,None,0,0,False,False),.60), ((.5,1,1,None,0,0,False,False),.65),
 ((1,1,.5,None,0,0,False,False),.65), ((.5,.6,.5,None,0,0,False,False),.75),
 ((1,.45,.5,None,0,0,False,False),.75), ((0,.3,.5,None,0,0,False,False),.75),
 ((.5,.2,.25,None,0,0,False,False),.8), ((.5,.08,.25,None,0,0,False,False),.8),
 ((.5,.03,.1,None,0,0,False,False),.8), ((1,.5,.1,None,0,0,False,False),.65),
 ((.5,.2,1,"pca",1,.4,False,False),.55), ((.5,.2,1,"moment",1,.4,False,False),.55),
 ((.5,.2,1,"inverse",1,.4,False,False),.55), ((.5,.2,1,"inverse",2,.4,False,False),.55),
 ((.5,.2,.5,"inverse",3,.4,False,False),.55), ((.5,.2,.5,"moment",2,.7,False,False),.55),
 ((.5,.12,.5,"pca",3,.7,False,False),.55), ((.5,.12,.5,"inverse",2,.7,False,False),.55),
 ((.5,.12,.3,"inverse",3,.2,False,False),.55), ((.5,.12,.15,"moment",1,.2,False,False),.55),
 ((.5,.12,.5,"inverse",2,.7,True,False),.5), ((.5,.12,.5,"inverse",2,.7,False,True),.5),
 ((.5,.12,.5,"inverse",2,.7,True,True),.5), ((.5,.12,.2,"pca",2,.35,True,True),.5),
 ((.25,.08,.15,"inverse",1,.20,True,True),.6), ((.75,.08,.15,"inverse",2,.2,True,True),.6),
 ((.5,.04,.08,"moment",2,.12,True,True),.65), ((.5,.04,.08,"inverse",3,.12,True,True),.65),
 ((.5,.02,.05,"inverse",1,.08,True,True),.7), ((.5,.01,.025,"inverse",2,.045,True,True),.7),
]
COMMON = list(itertools.product((0,.5,1), (0,.05,.15,.3,.6,1)))
DIRECT = list(itertools.product(("endpoint","contrast"),(.1,1.,10.),(.1,.5,1.)))


def save(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controls(m):
    f = m.f
    com = [(f.base*(1-mix)+mix*m.main)*amt for mix,amt in COMMON]
    x = f.z["direct"][f.d["g"]]
    a = f.action
    design = np.column_stack([a,x,interaction(x,a)])
    direct = []
    for route,reg,scale in DIRECT:
        if route == "endpoint":
            w = f.weights
            xc = w @ design[f.index]
            yc = w @ f.y[f.index]
            pred = (design-xc) @ ridge_coef(design[f.index]-xc,f.y[f.index]-yc,w,reg) + yc
        else:
            pred = design @ ridge_coef(design[f.i]-design[f.j],f.dy,m.w,reg)
        direct.append(scale*pred)
    return com,direct


def diff(f,p,h):
    i,j = f.ij[h].T
    return p[i]-p[j]


def err(p,y):
    return float(np.sqrt(np.mean((p-y)**2,axis=1)).mean())


def stage(args):
    torch.set_num_threads(1)
    d = read(args)
    split = np.asarray(d["branches"]).reshape(-1,2).tolist()
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    def fit(exclude):
        ids = [n for n in d["linked"] if n not in exclude]
        return BranchTransition(Fold(d,ids),out/"fits"/("_".join(map(str,sorted(exclude)))))
    if args.stage == "dev":
        decisions = {}
        arrays = {}
        for fnum, held in enumerate(split):
            valid = [v for v in d["branches"] if v not in held]
            panels = [fit(held+[v]) for v in valid]
            true = [diff(m.f,m.f.y,v) for m,v in zip(panels,valid)]
            inc = [diff(m.f,m.original(m.z,"open"),v) for m,v in zip(panels,valid)]
            def loss(pred):
                return np.mean([err(p,y) for p,y in zip(pred,true)])
            best = loss(inc)
            path,log = [],[]
            for n,(spec,alpha) in enumerate(SPECS):
                pred = [(1-alpha)*p+alpha*diff(m.f,m.atom(spec,m.z,"open"),v)
                        for p,v,m in zip(inc,valid,panels)]
                score = loss(pred)
                delta = max(float(np.max(np.abs(q-p))) for q,p in zip(pred,inc))
                accept = bool(score<best-1e-8)
                log.append(dict(round=n+1,before=best,candidate=score,accepted=accept,
                                maximum_prediction_change=delta))
                assert delta>1e-10, (held,n)
                for v,q in zip(valid,pred):
                    arrays[f"f{fnum}_r{n+1}_v{v}"] = q
                if accept:
                    path.append(n)
                    best,inc = score,pred
            for v,y in zip(valid,true):
                arrays[f"f{fnum}_truth_v{v}"] = y
            ctrl = [controls(m) for m in panels]
            winners = []
            for ix in range(2):
                scores = [loss([diff(m.f,c[ix][k],v) for m,c,v in zip(panels,ctrl,valid)])
                          for k in range(len(ctrl[0][ix]))]
                winners.append(int(np.argmin(scores)))
            decisions[str(fnum)] = dict(test=held,valid=list(map(int,valid)),path=path,log=log,
                                        common=winners[0],direct=winners[1])
        np.savez_compressed(out/"development_predictions.npz",**arrays)
        locked = dict(folds=decisions,source={p.name:sha(p) for p in
                      (Path(__file__),Path(__file__).with_name("branch_transition.py"),
                       Path(__file__).with_name("PROTOCOL.md"),args.annotation,args.counts)})
        save(out/"development.json",locked)
        return
    lock = json.loads((out/"development.json").read_text())
    for p in (Path(__file__),Path(__file__).with_name("branch_transition.py"),
              Path(__file__).with_name("PROTOCOL.md"),args.annotation,args.counts):
        assert lock["source"][p.name]==sha(p)
    rows,arrays = [],{}
    for fnum,held in enumerate(split):
        dec = lock["folds"][str(fnum)]
        assert dec["test"]==held
        m = fit(held)
        f = m.f
        path = dec["path"]
        com,direct = controls(m)
        swapped = m.z.copy()
        swapped[held] = swapped[held[::-1]]
        preds = dict(original=m.original(m.z,"open"),zero=0*f.base,common=f.base,
                     calibrated_common=com[dec["common"]],direct=direct[dec["direct"]],
                     open=m.predict(path,SPECS),no_state=m.predict(path,SPECS,no_state=True),
                     swapped=m.predict(path,SPECS,swapped,"swapped"),
                     restart=m.predict(path,SPECS,f.z["measured"],"measured"),
                     pca=m.predict(path,SPECS,ordinary_pca=True))
        arrays[f"f{fnum}_genes"]=f.genes
        for key,p in preds.items():
            arrays[f"f{fnum}_{key}_endpoints"] = p[np.concatenate([d["ends"][g] for g in held])]
        for h in held:
            key = f"g{h}"
            y = diff(f,f.y,h)
            arrays[key+"_truth"]=y
            scores = {}
            for k,p in preds.items():
                q = diff(f,p,h)
                arrays[key+"_"+k]=q
                scores[k]=err(q,y)
            rows.append(dict(prefix=int(h),contrasts=len(y),scores=scores))
    np.savez_compressed(out/"test_predictions.npz",**arrays)
    means={k:float(np.mean([r["scores"][k] for r in rows])) for k in rows[0]["scores"]}
    save(out/"test.json",dict(lock_sha=sha(out/"development.json"),rows=rows,means=means))
    print(json.dumps(means),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for option in ("annotation","counts","out"):
        p.add_argument("--"+option,type=Path,required=True)
    p.add_argument("stage",choices=("dev","test"))
    stage(p.parse_args())
