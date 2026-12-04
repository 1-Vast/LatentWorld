"""Forecast future bulk-blood RNA from two actual earlier samples per donor."""
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


def read(series):
    path = next(p for p in [Path(series+"-slice.gz"),Path(series+".txt.gz"),Path(series+".part")] if p.exists())
    columns = {}
    with gzip.open(path,"rt") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row:
                continue
            if row[0]=="!Sample_characteristics_ch1":
                key = row[1].split(":",1)[0].lower()
                columns[key]=[s.split(":",1)[-1].strip() for s in row[1:]]
            if row[0]=="ID_REF":
                gsm=row[1:]
                break
        # Fixed source-order slice, declared before computing any biological score.
        rr=csv.reader(f,delimiter="\t")
        data=[next(rr) for _ in range(1024)]
    assert all(len(r)==len(gsm)+1 for r in data)
    x = np.array([[float(v) if v and v.lower() not in ("null","na") else np.nan for v in r[1:]] for r in data]).T
    if series=="GSE56931":
        donor=np.array(columns["patient"])
        eligible=np.array(columns["biological group"])=="baseline"
        phase=np.array(columns["hour"],float)
        time=phase+24*np.array(columns["day"],float)
    else:
        donor=np.array(columns["subject"])
        is_dev=series=="GSE39445"
        conditions=columns["sleepprotocol" if is_dev else "sleep timing"]
        eligible=np.array([s.lower().strip()==("sleep extension" if is_dev else "in phase with respect to melatonin") for s in conditions])
        def hour(s):
            try:
                h,m=s.split(":")
                return float(h)+float(m)/60
            except ValueError:
                return np.nan
        phase=np.array([hour(s) for s in columns["timesampletaken" if is_dev else "time sample taken"]])
        seq=np.array([float(s) if s.replace(".","").isdigit() else np.nan for s in columns["hoursawake" if is_dev else "time point"]])
        eligible &= np.isfinite(phase)&np.isfinite(seq)
        time=phase.copy()
        for g in np.unique(donor[eligible]):
            idx=np.flatnonzero(eligible&(donor==g))
            idx=idx[np.argsort(seq[idx])]
            assert len(set(seq[idx]))==len(idx)
            time[idx]=phase[idx[0]]+np.r_[0,np.cumsum(np.diff(phase[idx])%24)]
    donors=sorted(g for g in set(donor[eligible]) if sum(eligible&(donor==g))>=4)
    sel=np.flatnonzero(eligible&np.isin(donor,donors))
    return x[sel],donor[sel],phase[sel],time[sel],np.array([r[0] for r in data]),np.array(gsm)[sel]


def harmonic(t, order):
    w=np.asarray(t)[...,None]*np.arange(1,order+1)*np.pi/12
    return np.concatenate((np.cos(w),np.sin(w)),axis=-1)


def prepare(x,donor,phase,time,tr):
    fit=np.isin(donor,tr)
    good=np.flatnonzero(np.isfinite(x[fit]).all(0)&(np.nanstd(x[fit],axis=0)>1e-6))
    mean=x[fit][:,good].mean(0)
    z=(np.where(np.isfinite(x[:,good]),x[:,good],mean)-mean)/np.maximum(x[fit][:,good].std(0),1e-6)
    h=harmonic(phase,2)
    hc=h.copy()
    centered=z.copy()
    for u in tr:
        rows=donor==u
        hc[rows]-=h[rows].mean(0)
        centered[rows]-=z[rows].mean(0)
    weight=np.linalg.lstsq(hc[fit],centered[fit],rcond=None)[0]
    strength=(hc[fit]@weight).var(0)/np.maximum(centered[fit].var(0),1e-5)
    kept=np.argsort(-strength,kind="stable")[:64]
    return z[:,kept],hc,centered[:,kept],good[kept]


def windows(donor,time,units):
    rows=[]
    for g in units:
        ids=np.flatnonzero(donor==g)
        ids=ids[np.argsort(time[ids])]
        for j in range(1,len(ids)-1):
            for lag in (1,2):
                for ahead in (1,2):
                    if j>=lag and j+ahead<len(ids):
                        i,k=ids[j-lag],ids[j+ahead]
                        h,u=time[ids[j]]-time[i],time[k]-time[ids[j]]
                        if 0<h<=13 and 0<u<=13:
                            rows.append((i,ids[j],k))
    return np.array(rows,int)


def predictions(x,donor,phase,time,tr,va):
    z,hc,cen,kept=prepare(x,donor,phase,time,tr)
    fit=np.isin(donor,tr)
    s,w=windows(donor,time,tr),windows(donor,time,va)
    i,j,k=w.T
    lag,ahead=time[j]-time[i],time[k]-time[j]
    obs=z[j]-z[i]
    midpoint=(z[j]+z[i])/2
    pred={"last":z[j],"average":midpoint}
    phasegrid=np.arange(48)*.5
    for order in (1,2):
        ix=[0,2] if order==1 else [0,1,2,3]
        coef=np.linalg.lstsq(hc[fit][:,ix],cen[fit],rcond=None)[0]
        now=harmonic(phasegrid,order)@coef
        past=harmonic(phasegrid[None,:]-lag[:,None],order)@coef
        future=harmonic(phasegrid[None,:]+ahead[:,None],order)@coef
        diff=now-past
        advance=future-(now+past)/2
        e=((obs[:,None,:]-diff)**2).mean(-1)
        for temp in (.05,.2,.8):
            score=-(e-e.min(1,keepdims=True))/temp
            weights=np.exp(score)
            weights/=weights.sum(1,keepdims=True)
            pred[f"secant.{order}.{temp}"]=midpoint+np.einsum("ij,ijk->ik",weights,advance)
        pred[f"hard.{order}"]=midpoint+advance[np.arange(len(w)),e.argmin(1)]
        absolute=((z[j,None,:]-now)**2).mean(-1)
        soft=np.exp(-(absolute-absolute.min(1,keepdims=True))/.2)
        soft/=soft.sum(1,keepdims=True)
        pred[f"absolute.{order}"]=midpoint+np.einsum("ij,ijk->ik",soft,advance)
        pred[f"no_offset.{order}"]=np.einsum("ij,ijk->ik",weights,future)
        # Random intercept cancels in the increment. Infer two continuous
        # quadrature coordinates per harmonic, then integrate by real time.
        for reg in (.1,1.,10.):
            zz=[]
            for n,(gap,forecast) in enumerate(zip(lag,ahead)):
                q=np.concatenate((harmonic([0],order),harmonic([-gap],order),harmonic([forecast],order)))
                def mixed(row):
                    cs,sn=np.split(row,2)
                    c,sncoef=np.split(coef,2,axis=0)
                    return np.concatenate((cs[:,None]*c+sn[:,None]*sncoef,-sn[:,None]*c+cs[:,None]*sncoef))
                a,b,c=[mixed(t) for t in q]
                d=a-b
                lat=np.linalg.solve(d@d.T+reg*np.eye(len(d)),d@obs[n])
                zz.append(midpoint[n]+lat@(c-(a+b)/2))
            pred[f"harmonic.{order}.{reg}"]=np.array(zz)
    def feats(rows):
        a,b,c=rows.T
        e=harmonic((time[b]-time[a]),1)
        f=harmonic((time[c]-time[b]),1)
        mid=(z[a]+z[b])/2
        change=z[b]-z[a]
        return np.column_stack([mid,change,e,f,*[change*t[:,None] for t in f.T]]),mid
    xx,base=feats(s)
    v,vbase=feats(w)
    d=cdist(xx,xx,"sqeuclidean")
    d2=cdist(v,xx,"sqeuclidean")
    scale=max(np.median(d),1e-8)
    for kernel in ("linear","rbf"):
        a,b=(xx@xx.T/xx.shape[1],v@xx.T/xx.shape[1]) if kernel=="linear" else (np.exp(-d/scale),np.exp(-d2/scale))
        ac=a-a.mean(0)[None,:]-a.mean(1)[:,None]+a.mean()
        bc=b-a.mean(0)[None,:]-b.mean(1)[:,None]+a.mean()
        eig,vec=np.linalg.eigh(ac)
        for mode in ("absolute","residual"):
            target=z[s[:,2]]-(base if mode=="residual" else 0)
            left,right=bc@vec,vec.T@(target-target.mean(0))
            for lam in (.1,1,10,100):
                yh=(left/(np.maximum(eig,0)+lam))@right+target.mean(0)
                pred[f"direct.{kernel}.{mode}.{lam}"]=yh+(vbase if mode=="residual" else 0)
    return {name:((out-z[k])**2).mean(1) for name,out in pred.items()},donor[k],kept,{"truth":z[k],"window":w,**pred}


def run(series):
    x,d,phase,t,labels,gsm=read(series)
    unique=sorted(set(d))
    units={g:int(hashlib.sha256(g.encode()).hexdigest()[:12],16) for g in unique}
    ranked=sorted(unique,key=units.get)
    folds=np.array_split(ranked,4)
    ans={}; archive={"gsm":gsm,"donor":d}
    for n,outer in enumerate(folds):
        tr=sorted(set(unique)-set(outer))
        inner=np.array_split(sorted(tr,key=units.get),3)
        cv={}
        for sub in inner:
            raw,groups,_,_=predictions(x,d,phase,t,sorted(set(tr)-set(sub)),sub)
            for name,loss in raw.items():
                cv[name]=cv.get(name,0)+sum(loss[groups==g].mean() for g in set(groups))
        best={f:min((s for s in cv if s.split(".")[0]==f),key=cv.get) for f in {s.split(".")[0] for s in cv}}
        raw,groups,keep,arrays=predictions(x,d,phase,t,tr,outer)
        archive.update({f"{n}/{s}":ar for s,ar in arrays.items()})
        archive[f"{n}/genes"]=labels[keep]
        for g in outer:
            if g in groups:
                ans[str(g)]={f:float(raw[s][groups==g].mean()) for f,s in best.items()}
    assert ans
    means={k:float(np.sqrt(np.mean([v[k] for v in ans.values()]))) for k in next(iter(ans.values()))}
    out={"study":series,"eligible_samples":len(x),"people":len(ans),"RMSE":means,"donor_MSE":ans,"input_rows":list(x.shape),"matrix_slice_sha256":hashlib.sha256(x.tobytes()).hexdigest()}
    np.savez_compressed(series+"-forecasts.npz",**archive)
    Path(series+"-scores.json").write_text(json.dumps(out,indent=2))
    print(series,len(ans),means,flush=True)


if __name__=="__main__":
    for study in sys.argv[1:]:
        run(study)
