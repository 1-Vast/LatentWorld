"""Independently replay nested choices, score saved contrasts and compare calibrated baselines."""
import hashlib
import itertools
import json
import pickle
from collections import defaultdict

import numpy as np
from gate import refit
from panels import Panels, ridge
from run100 import OUT, splitsets, write


def metric(panel, y, p):
    i,j=np.triu_indices(len(y),1)
    d=(y[i]-y[j])-(p[i]-p[j])
    if panel=="iris":
        return dict(rmse=float(np.mean(np.linalg.norm(d, axis=1)/np.sqrt(y.shape[1]))), endpoint=float(np.linalg.norm(y-p)/np.sqrt(y.size)))
    observed=(y[i]-y[j]).ravel()
    diff=(p[i]-p[j]).ravel()
    use=abs(observed)>1e-10
    pick=np.abs(p[:,0]-p.max())<=1e-9
    return dict(rmse=float(np.sqrt((d*d).mean())), hit=float(np.mean(np.abs(y[pick]-y.max())<=1e-10)),
                pair=float(np.mean(np.where(abs(diff[use])<=1e-9,.5,np.sign(observed[use])==np.sign(diff[use])))) if use.any() else .5,
                regret=float(y.max()-y[pick].mean()))


def direct_reference(f, data, groups, ref, mass):
    first=data.d["first"][f.g]
    def features(x,a):
        return np.column_stack((x,a,(x[:,:,None]*a[:,None,:]).reshape(len(a),-1)))
    idx=np.concatenate([f.train_rows[g] for g in f.tr])
    w=np.concatenate([np.full(len(f.train_rows[g]),1/len(f.train_rows[g])) for g in f.tr])
    t=data.d["y"][:,f.encoder["genes"]]
    design=features(first[idx],f.a[idx])
    mu=np.average(design,axis=0,weights=w)
    ym=np.average(t[idx],axis=0,weights=w)
    wt=np.sqrt(w/w.mean())[:,None]
    coef=ridge((design-mu)*wt,(t[idx]-ym)*wt)
    assert np.allclose((features(first,f.a)-mu)@coef+ym,f.direct)
    return {g: mass@((features(np.repeat(data.d["first"][[g]],len(ref),0),ref)-mu)@coef+ym) for g in groups}


def main():
    data=Panels()
    locks=json.loads((OUT/"lock.json").read_text())
    pred=np.load(OUT/"predictions.npz")
    gt=np.load(OUT/"gated_predictions.npz")
    calibrated=np.load(OUT/"calibrated_predictions.npz")
    recorded=json.loads((OUT/"scores.json").read_text())
    gap=0.
    for row in recorded:
        y=pred[row["key"]+"_true"]
        p=pred[row["key"]+"_"+row["name"]]
        gap=max(gap,max(abs(row[k]-v) for k,v in metric(row["panel"],y,p).items()))
    assert gap < 1e-10
    evidence=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    def add(panel, name, g, y, p):
        evidence[panel][name][int(g)].append(metric(panel,y,p))
    old_better=defaultdict(int)
    for (panel,fid,held),lock in zip(splitsets(data),locks):
        r=lock["rounds"]
        assert len(r)==100 and set(lock["inner"]).isdisjoint(held)
        loss=lock["initial"]
        for item in r:
            assert item["before"]==loss and item["keep"]==(item["proposed"]<loss-1e-12) and item["magnitude"]>1e-11
            if item["keep"]:
                loss=item["proposed"]
        assert loss==lock["final"]
        f=data.fold(panel,held)
        assert not set(held)&set(f.tr)
        if panel=="iris":
            idx=np.concatenate([f.train_rows[g] for g in f.tr])
            w=np.concatenate([np.full(len(f.train_rows[g]),1/(len(f.tr)*len(f.train_rows[g]))) for g in f.tr])
            ref,inverse=np.unique(f.a[idx],axis=0,return_inverse=True)
            mass=np.bincount(inverse,weights=w)
            mean=w@f.b[idx]
            dref=direct_reference(f,data,held,ref,mass)
            shared=pickle.loads((OUT/"weights"/f"{panel}_{fid}.pkl").read_bytes())["model"]
            for u,tag,ix,y in f.groups:
                if u in held:
                    z=np.repeat(f.z[[u]],len(ref),0)
                    q=shared.predict(ref,z*0,z,shared=True)
                    k=f"{panel}_{fid}_{u}_{tag}"
                    add(panel,"mean",u,y,np.broadcast_to(mean,y.shape))
                    add(panel,"common_cal",u,y,mean+f.b[ix]-mean)
                    add(panel,"shared_cal",u,y,mean+pred[k+"_shared"]-mass@q)
                    add(panel,"direct_cal",u,y,mean+f.direct[ix]-dref[u])
                    for mode in ("open","gated"):
                        add(panel,mode+"_cal",u,y,calibrated[k+"_"+mode])
        else:
            for label,omit,shared in (("no_mono_open",{"mono","mono_state"},False),("no_mono_shared",{"mono","mono_state"},True),
                                      ("only_common_training",{"mid","change","origin_mid","bounded","mono_state","supported","direct_state"},True)):
                model=refit(f,[q for q in r if q["spec"][0] not in omit])
                p=model.predict(f.a,f.s[f.g],f.z[f.g],shared=shared)
                for u,tag,idx,y in f.groups:
                    if u in held:
                        add(panel,label,u,y,p[idx])
            for u,tag,idx,y in f.groups:
                if u in held:
                    k=f"{panel}_{fid}_{u}_{tag}"
                    for name in ("gated","gated_swap","anchor"):
                        add(panel,name,u,y,gt[k+"_"+name])
                    for name in ("open","old","common","zero","direct"):
                        add(panel,name,u,y,pred[k+"_"+name])
                    before=metric(panel,y,pred[k+"_common"])["hit"]
                    after=metric(panel,y,gt[k+"_gated"])["hit"]
                    old_better["up" if after>before else "down" if after<before else "tie"]+=1
    out={}
    for panel,methods in evidence.items():
        out[panel]={}
        for m,by in methods.items():
            units={u:{k:float(np.mean([r[k] for r in rows])) for k in rows[0]} for u,rows in by.items()}
            out[panel][m]=dict(units=units,mean={k:float(np.mean([v[k] for v in units.values()])) for k in next(iter(units.values()))})
    result=dict(results=out,replayed_score_rows=len(recorded),max_metric_gap=gap,paired_hit_vs_common=dict(old_better),
                lung_lines=data.lines,monotherapy_observed=int(np.isfinite(data.mono).sum()),monotherapy_cells=int(data.mono.size),
                lock_sha256=hashlib.sha256((OUT/"lock.json").read_bytes()).hexdigest())
    write("audit.json",result)
    print({m:v["mean"] for m,v in out["iris"].items()},gap)
    print({m:v["mean"] for m,v in out["lung"].items() if "mono" in m or "training" in m})


if __name__=="__main__":
    main()
