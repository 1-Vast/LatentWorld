"""Leave a complete first or second exposure out of a two-stage clonal composition experiment."""
from itertools import combinations, product
from pathlib import Path
import argparse
import json
import numpy as np


ACTIONS = ("Cis","CoCl2","DabTram")
KEYS = list(product(range(3),repeat=2))


def norm(x):
    return x/x.sum(axis=-1, keepdims=True)


def logs(x):
    return np.log(np.maximum(x,1e-15))


def distance(pred, actual):
    mid = .5*(pred+actual)
    return dict(JSD=float(.5*np.sum(pred*(logs(pred)-logs(mid))+actual*(logs(actual)-logs(mid)))),
                TV=float(.5*np.sum(abs(pred-actual))))


def make_inputs(counts, train, axis, condition):
    # The baseline-only dictionary is the primary bound. A wider, train-defined axis
    # is kept identical for open, skip, and swapped models within each fold.
    mask = counts[0] >= 2
    if axis == "train":
        mask |= np.any(counts[[4+k for k in train]] >= 2,axis=0)
    summary = np.c_[counts[:,mask],counts[:,~mask].sum(axis=1)]
    remaining = norm(summary)[:,-1]
    if condition:
        summary = summary[:,:-1]
    p = norm(summary + .5/summary.shape[1])
    return p, remaining, mask


def candidates(p, train, i, j, cold, source=None):
    pre=p[0]
    source = i if source is None else source
    mid=p[1+source]
    # Never index a held second-stage endpoint to generate a candidate.
    inputs=np.stack([p[1+KEYS[k][0]] for k in train])
    ends=np.stack([p[4+k] for k in train])
    drug=np.array([KEYS[k][1] for k in train])==j
    selected=drug if np.any(drug) else np.ones(len(train),bool)
    template=ends[selected].mean(0)
    base=inputs[selected].mean(0)
    pooled=norm(np.mean(np.vstack([inputs,ends,pre[None]]),axis=0)+1e-12)
    drug_shift = logs(.95*template+.05*pooled)-logs(.95*base+.05*pooled)
    generic_shift=logs(.95*ends.mean(0)+.05*pooled)-logs(.95*inputs.mean(0)+.05*pooled)
    if cold and not np.any(drug):
        # Single-exposure probe from the independent first-stage arm of the unseen
        # second treatment. For same-drug continuations this is also the decision state.
        probe=logs(.95*p[1+j]+.05*pooled)-logs(.95*pre+.05*pooled)
    else:
        probe=drug_shift
    out={"carry":mid, "initial":pre, "common endpoint":template}
    params=(0.,.25,.5,.75,1.)
    def select(st,shift,b):
        return norm(st*np.exp(np.clip(b*shift,-18,18)))
    for v in params:
        out["action",v]=select(mid,drug_shift,v)
        out["generic",v]=select(mid,generic_shift,v)
        out["probe",v]=select(mid,probe,v)
        out["direct arithmetic",v]=(1-v)*mid+v*template
        if cold:
            out["probe direct arithmetic",v]=(1-v)*mid+v*p[1+j]
            out["probe direct selection",v]=out["probe",v]
        for w in (0.,.5,1.):
            # Log-linear, same-information direct predictor. Includes the candidate
            # when the coefficients of template and inverse reference are equal.
            direct=logs(mid)+v*logs(.95*template+.05*pooled)-w*logs(.95*base+.05*pooled)
            out["direct log",v,w]=norm(np.exp(direct-direct.max()))
    return out


def summary(items):
    return {k:float(np.mean([r[k] for r in items])) for k in items[0]}


def run(counts, axis, condition, hold, all_clocks=False, one_group=None):
    trace=[]; metrics={}; branch={}; archive={}; stratified={}
    paths=list(range(9 if all_clocks else 8))
    for group in range(3):
        if one_group is not None and group!=one_group:
            continue
        tr=[k for k in paths if KEYS[k][hold]!=group]
        te=[k for k in paths if k not in tr]
        p,rem,mask=make_inputs(counts,tr,axis,condition)
        cv={}
        for u in range(3):
            if u==group:continue
            t=[k for k in tr if KEYS[k][hold]!=u]; v=[k for k in tr if k not in t]
            # Inner validation uses only information from its own training fold.
            inner,_,_=make_inputs(counts,t,axis,condition)
            for k in v:
                i,j=KEYS[k]
                opts=candidates(inner,t,i,j,hold==1)
                for opt,pr in opts.items():
                    if isinstance(opt,tuple):cv.setdefault(opt,[]).append(distance(pr,inner[4+k])["JSD"])
        families=("action","generic","probe","direct")+(("probe direct",) if hold==1 else ())
        best={f:min((k for k in cv if k[0]==f or (f in ("direct","probe direct") and k[0].startswith(f+" "))),
                    key=lambda k:np.mean(cv[k])) for f in families}
        rr={}; branches={}
        for k in te:
            i,j=KEYS[k]
            opts=candidates(p,tr,i,j,hold==1)
            choices={**{n:opts[n] for n in ("initial","carry","common endpoint")},
                     **{n:opts[q] for n,q in best.items()}}
            # No treatment-specific new first-stage information. Keep the actual initial
            # distribution while applying the same frozen second-stage multiplier.
            opt=best["action"]
            mult=opts[opt]/p[1+i]
            choices["skip"]=norm(p[0]*mult)
            # Two other first protocols; score each swap separately, never average forecasts.
            for h in range(3):
                if h!=i:choices[f"swap {h}"]=norm(p[1+h]*mult)
            for name,pred in choices.items():
                name2="swap" if name.startswith("swap ") else name
                errs=distance(pred,p[4+k])
                rr.setdefault(name2,[]).append(errs)
                tags=["continue"] if i==j else ["change","stress switch" if 1 in (i,j) else "two anticancer treatments"]
                for tag in tags:
                    stratified.setdefault(tag,{}).setdefault(name2,{}).setdefault(str(i),[]).append(errs)
                branches.setdefault(name,{})[k]=pred
                archive[f"{group}/{k}/{name}"]=pred.astype("float32")
            archive[f"{group}/{k}/truth"]=p[4+k].astype("float32")
        for name,values in rr.items():metrics.setdefault(name,[]).append(summary(values))
        if hold==0:
            for name,items in branches.items():
                vals=[]
                for k,l in combinations(te,2):
                    vals.append(.5*np.sum(abs((items[k]-items[l])-(p[4+k]-p[4+l]))))
                n="swap" if name.startswith("swap ") else name
                branch.setdefault(n,[]).append(float(np.mean(vals)))
        trace.append(dict(held=ACTIONS[group],clock_axis="first" if hold==0 else "second",
                  selected=best,visible_lineages=int(mask.sum()),
                  endpoint_outside_dictionary=[float(rem[4+k]) for k in te],
                  measured_mid_outside_dictionary=[float(rem[1+KEYS[k][0]]) for k in te],
                  results={n:summary(v) for n,v in rr.items()}))
    return dict(mean={n:summary(v) for n,v in metrics.items()},three_folds=trace,
                by_path_type={tag:{n:summary([summary(v) for v in u.values()]) for n,u in methods.items()}
                              for tag,methods in stratified.items()},
                mean_branch_TV={n:float(np.mean(v)) for n,v in branch.items()}), archive


if __name__=="__main__":
    ps=argparse.ArgumentParser();ps.add_argument("counts");ps.add_argument("out");cfg=ps.parse_args()
    d=np.load(cfg.counts); x=d["reads"]
    totals={}; preds={}
    for axis,condition,hold in product(("baseline","train"),(False,True),(0,1)):
        key=f"{axis}/"+("conditional" if condition else "complete")+"/"+("first" if hold==0 else "second")
        totals[key],v=run(x,axis,condition,hold)
        if axis=="baseline" and not condition:
            preds.update({key+"/"+k:a for k,a in v.items()})
    totals["all_clocks/baseline/complete/first"],_=run(x,"baseline",False,0,True)
    np.savez_compressed(cfg.out+"-predictions.npz",**preds)
    Path(cfg.out+"-scores.json").write_text(json.dumps(totals,indent=2))
