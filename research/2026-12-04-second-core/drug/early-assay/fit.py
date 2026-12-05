"""Fit rate-lag and flexible readouts on independent biological backgrounds."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd


def int_rate(t,tau):
    return t if tau==0 else t+tau*np.expm1(-t/tau)


def schemas(df):
    enc=[]
    for a in ["action","line"]:
        enc.append(pd.get_dummies(df[a]).to_numpy(dtype=float))
    return enc


def forecast(df,tr,te,reg,direct_kind,shrink):
    # No test outcome enters centering or shrinkage hyperparameters.
    h=df.h.to_numpy();T=df.T0.to_numpy()
    x=df.x.to_numpy();y=df.y.to_numpy();groups=df.action.to_numpy()
    dose=np.round(df.dose.to_numpy(),8); line=df.line.to_numpy()
    def means(z):
        pv=np.full(len(z),np.mean(z[tr]))
        for q in np.unique(dose):
            i=tr[dose[tr]==q]
            if len(i):pv[dose==q]=np.mean(z[i])
        for a in np.unique(groups):
            for q in np.unique(dose):
                ok=(groups==a)&(dose==q);i=tr[ok[tr]]
                if len(i):
                    z0=z[i].mean();m=min(len(set(line[i])),4.)
                    pv[ok]=(m*z0+pv[ok])/(m+1)
        return pv
    mx=means(x);my=means(y);dx=x-mx;dy=y-my
    out={"common":my[te],"early rank":x[te],"constant":x[te]*T[te]/h[te]}
    def cal(i,tau,sh):
        gain=int_rate(T,tau)/int_rate(h,tau)
        if sh:
            z=gain[i]*dx[i];amp=float(np.clip(z@dy[i]/max(z@z,1e-9),0,1))
        else:amp=1.
        return amp*gain
    ts=(0.,6.,12.,24.,48.,96.); errors=[];scale=[]
    for tau in ts:
        v=cal(tr,tau,False);errors.append(np.mean((dy[tr]-v[tr]*dx[tr])**2));scale.append(v)
    best=int(np.argmin(errors));out["lag"]=my[te]+scale[best][te]*dx[te]
    # A common positive lag/calibration changes units, preserving every early ranking
    # if no action-dependent baseline is added and all members share a common clock.
    out["lag raw"]=scale[best][te]*x[te]
    out["common adjusted constant"]=my[te]+T[te]/h[te]*dx[te]
    global_slope=cal(tr,0,True)
    out["global slope"]=my[te]+global_slope[te]*dx[te]
    pred=global_slope.copy();coeff=global_slope.copy()
    for a in np.unique(groups):
        i=tr[groups[tr]==a]
        if not len(i):continue
        options=[cal(i,tau,True) for tau in ts]
        u=min(options,key=lambda z:float(np.mean((dy[i]-z[i]*dx[i])**2)))
        # Independent sources govern partial pooling, not the number of wells.
        units=len(np.unique(line[i]));frac=units/(units+shrink)
        mask=groups==a;pred[mask]+=frac*(u[mask]-pred[mask])
        b=float(dx[i]@dy[i]/max(dx[i]@dx[i],1e-9))
        coeff[mask]+=frac*(b-coeff[mask])
    out["action delay"]=my[te]+pred[te]*dx[te]
    out["action slope"]=my[te]+coeff[te]*dx[te]
    u=np.c_[x,dx,df.origin,df.dose,h/24.,T/96.]
    u=(u-u[tr].mean(0))/np.maximum(u[tr].std(0),.05);u=np.clip(u,-8,8)
    act,bg=schemas(df)
    # Numeric nonlinearity and an explicit drug-by-early-assay interaction.
    arr=[u,act,bg,act*u[:,0,None],act*u[:,3,None],bg*u[:,0,None]]
    if direct_kind:
        rng=np.random.default_rng(817)
        arr.extend([u*u,np.cos(u@rng.normal(size=(u.shape[1],48))+rng.uniform(0,2*np.pi,48))])
    F=np.column_stack(arr);F-=F[tr].mean(0)
    z=F[tr];mu=y[tr].mean()
    w=np.linalg.solve(z.T@z+reg*np.eye(z.shape[1]),z.T@(y[tr]-mu))
    out["direct"]=mu+F[te]@w
    return out


def folds(df,axis):
    if axis=="drug":
        keys=sorted(df.action.unique(),key=lambda k:hashlib.sha256(("early"+k).encode()).digest())
        return np.array([keys.index(k)%5 for k in df.action])
    if axis=="plate":return df.batch.to_numpy()
    return df.unit.to_numpy()


def fit(df,axis):
    group=folds(df,axis);ii=np.arange(len(df));out=defaultdict(list);indices=[];traces=[]
    for k in np.unique(group):
        tr=ii[group!=k];te=ii[group==k]
        vals=defaultdict(list)
        for v in np.unique(group[tr]):
            i=tr[group[tr]!=v];j=tr[group[tr]==v]
            if not len(i):continue
            for reg in (.3,3.,30.):
                for kind in (False,True):
                    pr=forecast(df,i,j,reg,kind,3.)
                    vals[(reg,kind)].append(np.mean((pr["direct"]-df.y.to_numpy()[j])**2))
        conf=min(vals,key=lambda c:np.mean(vals[c])) if vals else (3.,True)
        z=forecast(df,tr,te,*conf,3.)
        for name,val in z.items():out[name].extend(val)
        indices.extend(te.tolist());traces.append([str(k),list(conf)])
    df=df.iloc[np.array(indices)].copy().reset_index(drop=True)
    if axis=="drug":df["menu"]=df.menu.astype(str)+"|cold"+pd.Series(group[indices]).astype(str)
    return df,{k:np.asarray(v) for k,v in out.items()},traces


def assess(df,out):
    scores={};details={};y=df.y.to_numpy()
    for name,z in out.items():
        rows=[]
        for menu,sub in df.groupby("menu"):
            i=sub.index.to_numpy()
            if len(i)<2:continue
            e=y[i];q=z[i];pick=np.argsort(-q,kind="stable");left,right=np.triu_indices(len(i),1)
            # When a constant score ties actions, average the tied actions' measured regret.
            tied=np.isclose(q,q.max(),rtol=0,atol=1e-12)
            # Uniform expected maximum among cutoff ties for a three-assay decision.
            kk=min(3,len(i));cut=q[pick[kk-1]]
            fixed=e[q>cut+1e-12];tail=e[np.isclose(q,cut,rtol=0,atol=1e-12)]
            from math import comb
            need=kk-len(fixed);sort=np.sort(tail)
            exp=sum(comb(n,need-1)/comb(len(sort),need)*max(v,np.max(fixed,initial=-np.inf))
                    for n,v in enumerate(sort) if n>=need-1)
            rows.append(dict(menu=menu,unit=sub.unit.iloc[0],line=sub.line.iloc[0],dose=sub.dose.iloc[0],
                regret=e.max()-e[tied].mean(),regret3=e.max()-exp,win=np.isclose(e[tied],e.max()).mean(),
                rmse=np.sqrt(np.mean((e-q)**2)),branch=np.sqrt(np.mean(((e[left]-e[right])-(q[left]-q[right]))**2))))
        f=pd.DataFrame(rows)
        unit=f.groupby("unit")[["rmse","branch","regret","regret3","win"]].mean()
        scores[name]=dict(mean=unit.mean().to_dict(),units=unit.to_dict("index"),menus=len(f))
        details[name]=f
    return scores,details


def main():
    df=pd.read_csv("early-wells.csv").rename(columns={"T":"T0"});results={};arrays={};audit={}
    for study,axis in [("HTS007","line"),("HTS007","drug"),("Howard","line"),("Howard","plate")]:
        d=df[df.data==study].reset_index(drop=True);key=study+"-"+axis
        v,p,trace=fit(d,axis);scores,det=assess(v,p)
        assert np.allclose(det["constant"].regret,det["lag raw"].regret)
        results[key]=dict(scores=scores,choices=trace)
        if study=="HTS007" and axis=="line":
            for conc in sorted(v.dose.unique())[-2:]:
                idx=np.flatnonzero(np.isclose(v.dose.to_numpy(),conc))
                sub={k:u[idx] for k,u in p.items()}
                results[key+f"-dose-{conc:.5f}"]=dict(scores=assess(v.iloc[idx].reset_index(drop=True),sub)[0])
        arrays[key+"/truth"]=v.y
        for n,z in p.items():arrays[key+"/"+n]=z
    # Entire-study transfer uses relative rankings/contrasts. Remove only the mean
    # of concurrently available early assays; late menu means are evaluation labels.
    copy=df.copy()
    copy["x"]=copy.x-copy.groupby(["data","menu"]).x.transform("mean")
    copy["y"]=copy.y-copy.groupby(["data","menu"]).y.transform("mean")
    for target in ("PC9","Howard"):
        tr=np.flatnonzero(copy.data=="HTS007");te=np.flatnonzero(copy.data==target)
        z=forecast(copy,tr,te,3.,True,3.)
        key="HTS007-transfer-"+target
        results[key]=dict(scores=assess(copy.iloc[te].reset_index(drop=True),z)[0])
        arrays[key+"/truth"]=copy.y.to_numpy()[te]
        for n,v in z.items():arrays[key+"/"+n]=v
    Path("scores.json").write_text(json.dumps(results,indent=2));np.savez_compressed("predictions.npz",**arrays)


if __name__=="__main__":main()
