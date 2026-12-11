"""Choose one observation gain by independent future RNA; apply it in the cached state."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import acute_crossfit as ac


KINDS=("within","cross","direct")


def quartet(y):
    return (y[1,1]-y[1,0])-(y[0,1]-y[0,0])


def moments(truth, before, after):
    # Primary target is the sum of 4 h factorial MSE and its change since +1 h.
    actual=quartet(truth)
    e=quartet(before)-actual
    v=quartet(after)-quartet(before)
    err=np.stack((e[1],e[1]-e[0]))
    direction=np.stack((v[1],v[1]-v[0]))
    return np.stack((-np.mean(err*direction,axis=1),np.mean(direction*direction,axis=1)))


def predict_inner(raw, idx, tr, j):
    w,sample=ac.fit(np.asarray(raw[idx[tr]],float))
    genes,marker=w["genes"],w["marker"]
    legs=np.asarray(raw[np.ix_(idx[[j],:,:,0].ravel(),genes)],float).reshape(1,2,2,-1)
    early=np.where(np.isfinite(legs),legs,sample[:,:,:,0].mean((0,1,2))).mean(2)
    obs=np.asarray(raw[np.ix_(idx[[j],:,:,1].ravel(),genes[marker])],float).reshape(1,2,2,15)
    forecast,_=ac.predict(sample,early,obs,w,False)
    true=raw[idx[j,:,:,1:]][...,genes]
    score=w["score"][np.isfinite(true[...,w["score"]]).all((0,1,2))]
    pairs={kind:(forecast[kind+"_open"][0],forecast[kind+"_obs15"][0]) for kind in KINDS[:2]}
    pairs["direct"]=(forecast["direct0"][0],forecast["direct15"][0])
    return {k:moments(true[...,score],f[...,score],g[...,score]) for k,(f,g) in pairs.items()}


def run(panel, parent, out, verify_only):
    with np.load(panel,allow_pickle=False) as f:
        names,idx,platforms=ac.records(f)
        raw=f["expression"]
    out.mkdir(parents=True,exist_ok=True)
    ledger=[];folds=[];cache={}
    for scheme,i,tr,te in ac.splits(names,platforms):
        inner=[]
        for j in tr:
            other=tuple(v for v in tr if v!=j)
            assert not set(te)&(set(other)|{j})
            key=(other,int(j))
            if key not in cache:
                cache[key]=predict_inner(raw,idx,list(other),j)
            inner.append(cache[key])
        archive=parent/scheme/f"fold_{i}.npz"
        with np.load(archive,allow_pickle=False) as f:
            np.testing.assert_array_equal(f["test_rows"],idx[te])
            np.testing.assert_array_equal(f["train_rows"],idx[tr])
            saved=dict(train=names[tr],held=names[te],inner_train_moments=np.stack([[r[k] for k in KINDS] for r in inner]))
            det={}
            for k in KINDS:
                pairs=np.array([r[k] for r in inner]).mean(0)
                gain=float(np.clip(pairs[0].sum()/max(1e-18,pairs[1].sum()),0,1))
                det[k]=gain
                is_flow=k!="direct"
                before=f["z_"+k+"_open"] if is_flow else f["pred_direct0"].astype(float)
                own=f["z_"+k+"_obs15"] if is_flow else f["pred_direct15"].astype(float)
                methods={"open":before,"full":own,"future_gain":before+gain*(own-before)}
                if scheme=="hold2":
                    swap=f["z_"+k+"_swap_obs15"] if is_flow else f["pred_direct15_swap"].astype(float)
                    methods["swap_future_gain"]=before+gain*(swap-before)
                for label,value in methods.items():
                    key=k+"_"+label
                    if is_flow:
                        cut=value[:,:,:,0]
                        end=ac.advance(cut,f[k+"_recovery"],3)
                        np.testing.assert_allclose(end,value[:,:,:,1],atol=1e-9)
                        pred=f["center"]+np.stack((cut,end),axis=3)@f[k+"_basis"].T
                        saved[key+"_cut"]=cut
                    else:
                        pred=value
                    saved[key]=pred.astype(np.float32)
                    for n,u in enumerate(names[te]):
                        score=f["score"][f["valid_score"][n]]
                        vals=ac.risks(f["truth"][n][...,score],pred[n][...,score])
                        for metric,mse in vals.items():ledger.append((scheme,i,str(u),key,metric,float(mse)))
            saved["gains"]=np.array([det[k] for k in KINDS])
            folds.append(dict(scheme=scheme,fold=i,training=names[tr].tolist(),test=names[te].tolist(),gains=det))
            dest=out/f"{scheme}_{i}.npz"
            if verify_only:
                with np.load(dest,allow_pickle=False) as a:
                    assert a.files==list(saved)
                    for key,v in saved.items():np.testing.assert_array_equal(a[key],v)
            else:
                np.savez_compressed(dest,**saved)
    sums={}
    for s,_,u,method,metric,val in ledger:
        sums.setdefault((s,method,metric),{}).setdefault(u,[]).append(val)
    macro={};donors={}
    for (s,m,k),z in sums.items():
        unit={u:float(np.mean(v)) for u,v in z.items()}
        macro.setdefault(s,{}).setdefault(m,{})[k]=float(np.sqrt(np.mean(list(unit.values()))))
        donors.setdefault(s,{}).setdefault(m,{})[k]=unit
    summary=dict(folds=folds,rmse=macro,mse_by_donor=donors,inner_calibrations=len(cache),
                 loss="Equal-weight MSE of 4h history-by-action contrast and its 1-to-4h change. A single bounded scalar chosen on inner held donors only, applied at the stored 1h state.")
    if verify_only:
        assert json.loads((out/"summary.json").read_text())==summary
    else:
        with (out/"losses.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["scheme","fold","donor","method","metric","mse"]);w.writerows(ledger)
        (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("panel","parent","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--verify-only",action="store_true")
    run(**vars(p.parse_args()))
