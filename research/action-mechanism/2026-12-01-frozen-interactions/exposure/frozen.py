"""Leave out each compound and the target late repeat; learn the static basis in controls."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh, solve

HERE = Path(__file__).resolve().parent
EARLIER = HERE.parents[1]/"2026-12-01-supported-decisions/exposure"
sys.path.insert(0,str(EARLIER))
from score import prepare, rms, summarize


def scale(x,y):
    return max(0.,float(np.sum(x*y)/np.sum(x*x)))


def folds():
    data = prepare(EARLIER/"wells.npz")
    keys = sorted({k[2:] for k in data if all((t,r,*k[2:]) in data
                  for t in ("24.0","72.0") for r in ("rep1","rep2"))})
    drugs = np.array([k[0] for k in keys])
    doses = np.array([k[1] for k in keys])
    with np.load(HERE/"controls.npz") as ctl:
        covs = dict(zip(ctl["rep"],ctl["cov"]))
    for source,target in (("rep1","rep2"),("rep2","rep1")):
        x,y,truth = [np.stack([data[t,r,*k][0] for k in keys]) for t,r in
                     [("24.0",source),("72.0",source),("72.0",target)]]
        plates = np.array([data["72.0",target,*k][1] for k in keys])
        yield source,target,x,y,truth,plates,drugs,doses,covs[source]


def reduced(x,y,q):
    # Top right singular vectors of (X'X + lambda I)^(-1/2) X'Y.
    gram = x@x.T
    lam = np.trace(gram)/x.shape[1]
    dual = solve(gram + lam*np.eye(len(x)),y,assume_a="pos")
    energy = y.T @ (gram @ dual)
    _,vec = eigh((energy+energy.T)/2,subset_by_index=(y.shape[1]-8,y.shape[1]-1))
    return ((q@x.T)@dual@vec)@vec.T


def rank8(cov):
    _,vec = eigh(cov,subset_by_index=(len(cov)-8,len(cov)-1))
    return vec@vec.T


def first(x,y,drugs,cov):
    p = rank8(cov)
    perm = np.random.default_rng(20261201).permutation(x.shape[1])
    features = {"scalar": x, "frozen": x@p, "diagonal": x*np.diag(p), "permuted": x@p[np.ix_(perm,perm)]}
    pred = {name: np.empty_like(x) for name in [*features,"dynamic_rrr"]}
    for drug in sorted(set(drugs)):
        test = drugs==drug
        for name,value in features.items():
            pred[name][test] = value[test]*scale(value[~test],y[~test])
        pred["dynamic_rrr"][test] = reduced(x[~test],y[~test],x[test])
    return {**pred,"zero": x*0,"carry": x}


def metrics(pred,truth,plates,doses):
    rows = []
    for name,value in pred.items():
        for row in summarize(truth,rms(value),plates,doses):
            indices = plates==row["plate"]
            row.update(arm=name,rmse=float(rms(value[indices]-truth[indices]).mean()))
            rows.append(row)
    return rows


def save(round_id,rows,extra):
    names = sorted({r["arm"] for r in rows})
    macro = {a:{k:float(np.mean([r[k] for r in rows if r["arm"]==a])) for k in ("rmse","within_dose","regret")}
             for a in names}
    receipt = dict(macro=macro,plates=rows,diagnostics=extra,
                   inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (EARLIER/"wells.npz",HERE/"controls.npz")})
    (HERE/f"e{round_id}.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print({k:round(v["rmse"],6) for k,v in macro.items()})


def run():
    rows = []
    for source,target,x,y,truth,plate,drugs,doses,cov in folds():
        summaries = metrics(first(x,y,drugs,cov),truth,plate,doses)
        rows.extend(dict(r,source=source,target=target) for r in summaries)
    save(1,rows,{})


if __name__=="__main__":
    run()
