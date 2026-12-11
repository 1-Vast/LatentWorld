import inspect
import json
import pickle
from pathlib import Path

import numpy as np

from data import Panel
import estimator
from estimator import Study
from rounds import direct, groups, sha, summarize


def save_fit(s,c,dt,train):
    fitted=[]
    impl=estimator.Ridge.__init__
    def capture(model,*args,**kwargs):
        impl(model,*args,**kwargs)
        fitted.append((inspect.currentframe().f_back.f_code.co_name,model))
    estimator.Ridge.__init__=capture
    try:
        f=s.fit(c,train)
        dp=direct(s,dt,train)
    finally:
        estimator.Ridge.__init__=impl
    np.savez("geometry.npz",basis=f.projection.basis,scale=f.projection.std)
    with open("weights.pkl","wb") as w:
        pickle.dump(dict(models=fitted,projection=vars(f.projection),config=c,direct=dt,train=train),w)
    return f,dp


def draw_swaps(p,ids,count,seed):
    rng=np.random.default_rng(seed)
    blocks=p.blocks(ids)
    allindices=[]
    for _ in range(count):
        ix=np.arange(len(p.y))
        for v in blocks:
            for a in (0,1):
                j=v[p.a[v]==a]
                j=rng.permutation(j)
                ix[j]=np.roll(j,1)
        assert (ix[ids]!=ids).all()
        allindices.append(ix)
    return np.array(allindices)


def bernstein(p,ids):
    out=[]
    rng=np.random.default_rng(43211)
    for v in p.blocks(ids):
        t=[p.y[v[p.a[v]==a]] for a in (0,1)]
        vals=rng.choice(t[1],(3000,len(t[1]))).mean(1)-rng.choice(t[0],(3000,len(t[0]))).mean(1)
        out.append(dict(plate=p.p[v[0]],window=float(p.t[v[0]]),observed=float(t[1].mean()-t[0].mean()),
                        within_plate_95=np.quantile(vals,[.025,.975]).tolist(),per_arm=[len(x) for x in t]))
    return out


def main():
    freeze=json.loads(Path("frozen.json").read_text())
    for k,v in freeze["hashes"].items():
        assert sha(k)==v,k
    p=Panel()
    s=Study(p)
    f,dp=save_fit(s,freeze["world"],freeze["direct"]["candidate"],p.dev)
    c=freeze["world"]
    tests={}
    arrays=dict(plate=p.p,window=p.t,well=p.well,action=p.a,observed=p.y,source=p.source,
                measured_mid=p.m,common_mid=f.base,predict_delta=f.delta)
    for name,ids in [("Howard",p.serial),("Yang",p.yang)]:
        swap=draw_swaps(p,ids,64,19720509)
        pwrong=np.stack([f.deploy(f.open_z[ix]) for ix in swap])
        mwrong=np.stack([f.deploy(f.teacher_z[ix]) for ix in swap])
        preds=dict(open=f.open,common=f.common,direct=dp,skip=f.deploy(np.zeros_like(f.open_z)),measured=f.measured)
        allscores={}
        grouped={}
        for label,y in preds.items():
            rec=groups(p,ids,y)
            grouped[label]=rec
            allscores[label]=summarize(rec)
            arrays[name+"_"+label]=y[ids]
        for label,yy in [("wrong",pwrong),("measured_wrong",mwrong)]:
            rec=[groups(p,ids,y) for y in yy]
            # A negative control is a randomly chosen mismatched assignment.
            # Average its score over permutations, never ensemble the shifted predictions.
            scores=[summarize(r) for r in rec]
            allscores[label]={k:float(np.mean([a[k] for a in scores])) for k in scores[0]}
            grouped[label]=[{**grp,**{k:float(np.mean([r[j][k] for r in rec])) for k in
                ("estimate","contrast_sq","factual_sq","hit","loss")}} for j,grp in enumerate(rec[0])]
            arrays[name+"_"+label]=yy[:,ids]
        arrays[name+"_rows"]=ids
        arrays[name+"_permutation"]=swap[:,ids]
        ds=f.delta[ids]
        actual=p.m[ids]-f.base[ids]
        def center(z):
            return np.concatenate([z[p.g[ids]==g]-z[p.g[ids]==g].mean(axis=0) for g in np.unique(p.g[ids])])
        rsq=1-np.sum((center(ds)-center(actual))**2,axis=0)/np.maximum(1e-15,np.sum(center(actual)**2,axis=0))
        tests[name]=dict(scores=allscores,windows=grouped,midpoint_within_r2=rsq.tolist(),
                         assay=bernstein(p,ids),distinct_plates=len(set(p.p[ids])),
                         wells=len(set(zip(p.p[ids],p.well[ids]))),rows=len(ids))
    q=f.projection
    summary=dict(tests=tests,repeat= q.repeat.tolist(),predict=q.predict.tolist(),sensitivity=q.sensitivity.tolist(),
                 decision_space_dim=q.basis.shape[1],rounds=len(freeze["rounds"]),accepted=sum(r["accepted"] for r in freeze["rounds"]),
                 freeze_sha256=sha("frozen.json"))
    Path("summary.json").write_text(json.dumps(summary,indent=2))
    np.savez_compressed("predictions.npz",**arrays)
    for k,r in tests.items():
        print(k,{n:round(t["contrast_rmse"],5) for n,t in r["scores"].items()})


if __name__=="__main__":
    main()
