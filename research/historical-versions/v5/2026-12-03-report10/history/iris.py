"""Condition-level response tests. No untreated RNA or culture pairing is imputed."""
import argparse
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np


def ridge(x, y, w):
    w = w / sum(w)
    center = w @ x
    xs = x - center
    var = w @ (xs**2)
    var[var < 1e-10] = 1
    base = w @ y
    coef = np.linalg.solve(xs.T @ (xs*w[:,None]) + np.diag(0.1*var),
                           xs.T @ ((y-base)*w[:,None]))
    return lambda new: (new - center) @ coef + base


def baseline(f, a):
    return np.column_stack([f, a, (f[:,:,None]*a[:,None,:]).reshape(len(f),-1)])


def extra(x, a, mid):
    return np.column_stack([x,mid,(mid[:,:,None]*a[:,None,:]).reshape(len(x),-1)])


def evaluate(counts, n, first, last, is_mid, threshold, arrays):
    ngood = n >= threshold
    firsts = np.unique(first,axis=0,return_inverse=True)[1]
    mids = {firsts[i]:i for i in np.flatnonzero(is_mid & ngood)}
    endpoints = {g:np.flatnonzero((firsts==g)&~is_mid&ngood) for g in mids}
    linked = [g for g in mids if len(endpoints[g])]
    branches = [g for g in linked if len(endpoints[g])>=2]
    nrm = np.log1p(10000*np.divide(counts, counts.sum(axis=1,keepdims=True),
                                   out=np.zeros_like(counts,dtype=float),where=counts.sum(axis=1,keepdims=True)>0))
    folds=[]
    for g,h in itertools.combinations(branches,2):
        train = [v for v in linked if v not in (g,h)]
        ix = np.concatenate([endpoints[v] for v in train])
        weights = np.concatenate([np.ones(len(endpoints[v]))/len(endpoints[v]) for v in train])
        midrows = np.array([mids[v] for v in train])
        genes = np.argsort(-(weights @ nrm[ix]),kind="stable")[:64]
        y = nrm[:,genes]
        f, a = first[ix], last[ix]
        target = y[ix]
        mids_y = y[midrows]
        center = mids_y.mean(axis=0)
        basis = np.linalg.svd(mids_y-center,full_matrices=False)[2][:3].T
        q = (mids_y-center) @ basis
        midread = ridge(first[midrows],q,np.ones(len(q)))
        heldmid = []
        for i in range(len(train)):
            keep = np.arange(len(train))!=i
            heldmid.append(ridge(first[midrows][keep],q[keep],np.ones(keep.sum()))(first[midrows][i]))
        ix_in = np.array([train.index(v) for v in firsts[ix]])
        x = baseline(f,a)
        common = ridge(a,target,weights)
        direct = ridge(x,target,weights)
        join = np.vstack([extra(x,a,q[ix_in]),extra(x,a,np.asarray(heldmid)[ix_in])])
        readout = ridge(join,np.vstack([target,target]),np.tile(weights,2))
        trained_actions = set(map(tuple,a))
        for v,other in ((g,h),(h,g)):
            j=endpoints[v]
            af=last[j]
            xf=baseline(first[j],af)
            own=(y[mids[v]]-center) @ basis
            swapped=(y[mids[other]]-center) @ basis
            pred=dict(common=common(af),direct=direct(xf))
            for label,z in (("actual",own),("wrong",swapped),("estimated",midread(first[mids[v]]))):
                pred[label]=readout(extra(xf,af,np.broadcast_to(z,(len(j),len(z)))))
            left,right=np.array(list(itertools.combinations(range(len(j)),2))).T
            in_train = np.array([tuple(row) in trained_actions for row in af])
            ok=in_train[left]&in_train[right]
            diff=y[j[left]]-y[j[right]]
            delta={"zero":np.zeros_like(diff),**{k:value[left]-value[right] for k,value in pred.items()}}
            stat={}
            for label,hat in delta.items():
                er=np.sqrt(np.mean((hat-diff)**2,axis=1))
                stat[label] = dict(branch=float(er.mean()), seen=float(er[ok].mean()) if ok.any() else None,
                                   endpoint=float(np.sqrt(np.mean((pred[label]-y[j])**2,axis=1)).mean()) if label in pred else None)
            key = f"n{threshold}_p{v}_q{other}"
            arrays[key+"_truth"] = y[j]
            for label,yp in pred.items():
                arrays[key+"_"+label] = yp
            arrays[key+"_seen"] = in_train
            arrays[key+"_genes"] = genes
            folds.append(dict(held=int(v),other=int(other),n_end=len(j),n_pairs=len(left),
                              n_seen=int(ok.sum()),stats=stat,key=key))
    overall={}
    units={}
    for label in folds[0]["stats"]:
        units[label]={}
        for v in branches:
            r=[x for x in folds if x['held']==v]
            units[label][int(v)]={}
            for metric in ("branch","seen","endpoint"):
                values=[x['stats'][label][metric] for x in r if x['stats'][label][metric] is not None]
                units[label][int(v)][metric]=float(np.mean(values)) if values else None
        overall[label]={}
        for metric in ("branch","seen","endpoint"):
            vals=[v[metric] for v in units[label].values() if v[metric] is not None]
            overall[label][metric]=float(np.mean(vals)) if vals else None
    return dict(mid=len(mids),linked=len(linked),endpoints=sum(len(endpoints[g]) for g in linked),
                branching=len(branches), branch_pairs=int(sum(len(endpoints[g])*(len(endpoints[g])-1)//2 for g in branches)),
                folds=folds,by_prefix=units,overall=overall)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("counts",type=Path)
    p.add_argument("annotation",type=Path)
    args=p.parse_args()
    z=np.load(args.counts)
    with gzip.open(args.annotation,"rt") as f:
        rows=sorted(csv.DictReader(f),key=lambda r:int(r["barcode_number"]))
    assert [int(r['barcode_number']) for r in rows]==list(range(1,97))
    keys=[k[6:] for k in rows[0] if k.startswith("step2_") and not k.startswith("step2_code") and not k.startswith("step2_step3")]
    assert len(keys)==6
    first=np.array([[int(r["step2_"+s]) for s in keys] for r in rows])
    last=np.array([[int(r["step3_"+s]) for s in keys] for r in rows])
    is_mid=np.all(last==-1,axis=1)
    assert all(is_mid[i]==(r["sequenced_after"]=="step2") for i,r in enumerate(rows))
    arrays={}
    result={t:evaluate(z["counts"],z["n"],first,last,is_mid,t,arrays) for t in (5,10,20)}
    (args.out/"iris.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    np.savez_compressed(args.out/"iris_predictions.npz",**arrays)
    print(result[10]['overall'])


if __name__=="__main__":
    main()
