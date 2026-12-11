"""Hold out entire human clone-culture experiments, keeping only assigned media."""
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.linalg import expm
import torch

from chspc_metadata import URL, HTTPRange, values


HERE=Path(__file__).resolve().parent
FATE=("Progenitor","Ery","Neutrophils","Monocyte","Other_granulocyte","MK")
KEYS=("clone_exp_id","well_id","exp_id","condition","matching_status","top_level_cell_type","sample_day_as_int")
torch.set_num_threads(1)


def read():
    with HTTPRange() as stream,h5py.File(stream,"r") as f:
        raw=pd.DataFrame({k:values(f["obs"],k) for k in KEYS})
        receipt={"source":URL,"etag":stream.etag,"transferred_metadata_bytes":stream.bytes_received}
    p=raw[raw.matching_status.astype(str)=="matched to well"].copy()
    for k in KEYS[:4]:
        p=p[~p[k].astype(str).str.lower().isin({"","nan","none","unassigned","unknown","-1"})]
    p["day"]=pd.to_numeric(p.sample_day_as_int,errors="coerce")
    p=p.loc[p.day>=0].copy()
    p["unit"]=p.exp_id.astype(str)+"|"+p.well_id.astype(str)
    by=p.groupby("unit",observed=True).clone_exp_id.nunique()
    rights=p.groupby("clone_exp_id",observed=True)[["unit","condition"]].nunique()
    p=p[p.unit.isin(by.index[by==1])&p.clone_exp_id.isin(rights.index[(rights==1).all(axis=1)])].copy()
    label={"MEP":"Progenitor","BEP":"Progenitor","MEBEMP":"Progenitor","BEMP":"Progenitor","GMP":"Progenitor",
           "Mast":"Other_granulocyte","Basophils":"Other_granulocyte","Eosinophil":"Other_granulocyte"}
    p["type"]=p.top_level_cell_type.astype(str).replace(label)
    return p[p.type.isin(FATE)],receipt


def examples(f):
    train=[];test=[]
    for unit,block in f.groupby("unit",sort=True):
        time_keys=sorted(block.day.unique())
        if len(time_keys)<2:
            continue
        ex=int(block.exp_id.iloc[0])
        a=str(block.condition.iloc[0])
        cells={t:block.loc[block.day==t,"type"].value_counts().reindex(FATE,fill_value=0).to_numpy()
               for t in time_keys}
        slots=list(zip(time_keys,time_keys[1:])) if ex in {3,4,5,6} else [(time_keys[0],time_keys[-1])]
        if ex not in {3,4,5,6,7,8}:
            continue
        bucket=train if ex in {3,4,5,6} else test
        for t,s in slots:
            p,q=cells[t],cells[s]
            if min(p.sum(),q.sum())<2:
                continue
            bucket.append((ex,unit,a,float(t),float(s-t),p/p.sum(),q/q.sum()))
    return train,test


def arrays(samples,conditions):
    exp,unit,act,t,dt,p,q=zip(*samples)
    return np.array(exp),np.array(unit),np.array([conditions.index(a) for a in act]),np.array(t),np.array(dt),np.stack(p),np.stack(q)


def multigroup(train,conditions,kind):
    _,_,a,_,dt,p,q=train
    pi=np.stack([q[a==i].mean(0) for i in range(len(conditions))])
    t0=np.c_[a,dt]
    strat,key=np.unique(t0,axis=0,return_inverse=True)
    tags=torch.as_tensor(strat[:,0].astype(int))
    time=torch.as_tensor(strat[:,1]/5,dtype=torch.float64)
    x=torch.as_tensor(p)
    y=torch.as_tensor(q)
    uni,counts=np.unique(a,return_counts=True)
    scale=torch.as_tensor(np.array([1/counts[np.searchsorted(uni,k)] for k in a])/len(conditions))
    equilibrium=torch.as_tensor(pi)
    params=torch.nn.Parameter(torch.full((6,6),-3.,dtype=torch.float64))
    resp=torch.nn.Parameter(torch.full((len(conditions),),-1.,dtype=torch.float64))
    optim=torch.optim.Adam([params,resp],lr=.07)
    off=1-torch.eye(6,dtype=torch.float64)
    reset=equilibrium[:,None,:]-torch.eye(6,dtype=torch.float64)

    def generator():
        rate=torch.nn.functional.softplus(params)*off
        base=rate-torch.diag(rate.sum(-1))
        shape=torch.nn.functional.softplus(resp)[:,None,None]*reset
        if kind=="pooled":
            return base.expand_as(shape)
        if kind=="relax":
            return shape
        return base+shape

    for _ in range(220):
        kernel=torch.linalg.matrix_exp(generator()[tags]*time[:,None,None])
        yhat=(x[:,None,:]@kernel[key]).squeeze(1)
        loss=(scale[:,None]*(y-yhat).square()).sum()/6
        optim.zero_grad()
        loss.backward()
        optim.step()
    return generator().detach().numpy()


def predict(q,a,delta,p):
    out=[]
    for g,t,x in zip(a,delta,p):
        half=expm(q[g]*t/10)
        v=x@half@half
        np.testing.assert_allclose(v,x@expm(q[g]*t/5),atol=1e-11)
        out.append(v)
    r=np.stack(out)
    np.testing.assert_allclose(r.sum(1),1,atol=1e-11)
    assert r.min()>-1e-10
    return r


def features(a,t,d,p,n):
    condition=np.eye(n)[a]
    timing=np.c_[t/10,d/5,t*d/50]
    return np.c_[condition,timing,p,(condition[:,:,None]*np.c_[timing,p][:,None,:]).reshape(len(a),-1)]


def direct(x,y,x_test):
    m=x.mean(0)
    s=np.maximum(x.std(0),.1)
    xx=(x-m)/s
    w=np.linalg.solve(xx.T@xx+8*np.eye(xx.shape[1]),xx.T@(y-y.mean(0)))
    v=np.maximum((x_test-m)/s@w+y.mean(0),1e-7)
    return v/v.sum(1,keepdims=True)


def main():
    observations,receipt=read()
    train,test=examples(observations)
    conditions=sorted({r[2] for r in train}&{r[2] for r in test})
    train=[r for r in train if r[2] in conditions]
    test=[r for r in test if r[2] in conditions]
    tr=arrays(train,conditions)
    group,unit,a,t,d,p,y=arrays(test,conditions)
    assert not set(tr[0])&set(group) and len(set(unit))==len(unit)
    x=features(*tr[2:6],len(conditions))
    predicted={"persistence":p,"direct":direct(x,tr[-1],features(a,t,d,p,len(conditions))),
               "common_action":np.stack([tr[-1][tr[2]==k].mean(0) for k in a])}
    for name in ("pooled","relax","conditional"):
        q=multigroup(tr,conditions,name)
        predicted[name]=predict(q,a,d,p)
    result={}
    for model,out in predicted.items():
        each=np.mean((out-y)**2,axis=1)
        per={str(g):np.mean(each[group==g]) for g in sorted(set(group))}
        action={name:float(np.sqrt(each[a==i].mean())) for i,name in enumerate(conditions)}
        result[model]=dict(rmse=float(np.sqrt(np.mean(list(per.values())))),
                           by_experiment={k:float(np.sqrt(v)) for k,v in per.items()},by_media=action)
    record=dict(source=receipt,support={"train_intervals":len(train),"train_wells":len(set(tr[1])),
                "test_wells":len(test),"media":conditions,
                "test_by_experiment_and_medium":{str(g):{c:int(sum((group==g)&(a==j)))
                                                   for j,c in enumerate(conditions)} for g in np.unique(group)}},
                models=result,
                scope="Held human experiments; observed assigned-medium continuation only; no same-clone alternative medium.")
    (HERE/"chspc_scores.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
