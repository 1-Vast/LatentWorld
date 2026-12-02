import hashlib
import json
from pathlib import Path
import numpy as np
from panels import SOURCE,panels
from experiment import seeds,rmse
from time_adapter import fit_clock

ROOT=Path(__file__).resolve().parent


def fit_groups(p):
    if p.key in ("cuomo","jerber"):
        d=np.load(SOURCE/(p.key+".npz"))
        x=d["mean"]
        valid=np.isfinite(x).all((1,2)) & (d["cells" if p.key=="cuomo" else "counts"]>=10).all(1)
        if p.key=="cuomo":
            groups=d["experiment"];train=valid&(d["split"]=="train")
            order=sorted(set(groups[train]),key=lambda v:hashlib.sha256(v.encode()).digest())
            train &= ~np.isin(groups,order[:3])
        else:
            groups=d["donor"];test=valid&(d["unit"]=="pool1")
            train=valid&(d["unit"]=="pool10")&~np.isin(groups,groups[test])
            train &= np.array([hashlib.sha256(v.encode()).digest()[0]>=52 for v in groups])
        np.testing.assert_allclose(x[train],p.fit)
        return groups[train]
    if p.key.startswith("larry"):
        d=np.load(SOURCE/"larry.npz")
        k=list(d["arms"]).index(p.key.removeprefix("larry_"))
        ix=[0,1+k,3+k]
        take=(d["count"][:,ix]>0).all(1)&(d["split"]=="train")
        np.testing.assert_array_equal(d["x"][take][:,ix],p.fit)
        return d["clone"][take].astype(str)
    return None


def intervals(p):
    groups=fit_groups(p)
    if groups is None:return dict(available=False)
    unique=sorted(set(groups),key=lambda u:hashlib.sha256(("cal"+str(u)).encode()).digest())
    if len(unique)<6:return dict(available=False,fit_units=len(unique))
    n=min(len(unique)-2,max(4,int(np.ceil(.25*len(unique)))))
    cal=np.isin(groups,unique[:n])
    rows,t=seeds(p.fit[~cal],p.times,"full")
    m=fit_clock(rows,t);m.save(ROOT/"weights"/(p.key+"_calibration_fit.npz"))
    def band(arr):
        conf=m.start(arr.reshape(-1,arr.shape[-1]))
        c=np.cumsum(conf.mass,1)
        time=m.origin+m.span*m.grid
        return [time[np.argmax(c>=a,axis=1)].reshape(arr.shape[:2]) for a in (.1,.9)]
    lo,hi=band(p.fit[cal])
    residual=np.maximum.reduce([np.zeros_like(lo),lo-p.times,p.times-hi])
    scores=[residual[groups[cal]==u].max() for u in unique[:n]]
    rank=int(np.ceil((n+1)*.8))
    margin=float(np.sort(scores)[rank-1])
    base_l,base_h=band(p.test)
    new_l,new_h=np.maximum(p.times[0],base_l-margin),np.minimum(p.times[-1],base_h+margin)
    def describe(l,h):
        keys=np.unique(p.group);keep=(l<=p.times+1e-9)&(h>=p.times-1e-9)
        return dict(group_joint=float(np.mean([keep[p.group==g].all() for g in keys])),
                    point=float(np.mean([keep[p.group==g].mean() for g in keys])),
                    width=float(np.mean([np.mean((h-l)[p.group==g]) for g in keys])))
    np.savez_compressed(ROOT/"predictions"/(p.key+"_intervals.npz"),rawlo=base_l,rawhi=base_h,lo=new_l,hi=new_h,
                        group=p.group,cal_scores=scores,cal_groups=unique[:n],time=p.times)
    return dict(available=True,fit=len(unique)-n,cal=n,test=len(set(p.group)),margin=margin,span=float(m.span),
                raw=describe(base_l,base_h),conformal=describe(new_l,new_h))


def null(p):
    x,labels=seeds(p.fit,p.times,"ends")
    missing=~np.isfinite(labels)
    f=np.load(ROOT/"predictions"/(p.key+"_ends.npz"))
    pairs=f["pairs"];truth=f["truth"];raw=x[missing]
    scores={}
    if np.any(missing):
        for seed in range(16):
            rng=np.random.default_rng(101+seed)
            noise=x.copy()
            noise[missing]=np.take_along_axis(raw,np.argsort(rng.random(raw.shape),axis=0),axis=0)
            m=fit_clock(noise,labels);m.save(ROOT/"weights"/(p.key+f"_null{seed}.npz"))
            values=np.stack([m.advance(m.start(p.test[:,i]),p.times[j]-p.times[i],"day").mean() for i,j in pairs],1)
            scores[str(seed)]=rmse(values,truth,p.group,pairs)
            np.savez_compressed(ROOT/"predictions"/(p.key+f"_null{seed}.npz"),prediction=values)
    real=rmse(f["mixed_rna"],truth,p.group,pairs)
    base=rmse(f["anchors_rna"],truth,p.group,pairs)
    return dict(real=real,base=base,null_mean=float(np.mean(list(scores.values()))),
                null_at_least_as_good=sum(v<=real+1e-12 for v in scores.values()),individual=scores)


if __name__=="__main__":
    receipt={}
    for p in panels():
        receipt[p.key]=dict(intervals=intervals(p),null=null(p))
    (ROOT/"followup.json").write_text(json.dumps(receipt,indent=2))
    print("follow-up complete")
