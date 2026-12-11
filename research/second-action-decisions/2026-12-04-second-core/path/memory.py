"""Fit and score origin-conditional lag memory using two fixed adjacent edge laws."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import temporal as t


def external():
    src=Path("/root/autodl-tmp/lcw_horizon10_20261203/source")
    panel=pd.read_csv("/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv",sep="\t")
    for name in ("strober","tcell","sleep"):
        z=np.load(src/(name+".npz"))
        lookup={str(s).split(".")[0]:j for j,s in enumerate(z["genes"])}
        genes=[s for s in (panel.gene_symbol if name=="sleep" else panel.gene_id) if s in lookup]
        if len(genes)<128:
            raise ValueError((name,len(genes)))
        groups=z["groups"].astype(str)
        order=sorted(range(len(groups)),key=lambda j:hashlib.sha256(("memory-held-"+groups[j]).encode()).digest())
        fold=np.empty(len(groups),int);fold[order]=np.arange(len(groups))%4
        np.savez_compressed(name+".npz",bag=z["x"][:,:4,[lookup[s] for s in genes]],genes=genes,
                            ids=z["ids"],groups=groups,fold=fold,time=z["times"][:4])


def training_tables(f):
    v,b,tr,va,genes,codes,h,idx,y,d=f
    counts=np.stack([(y*(b[tr,0]==e)[:,:,None]).sum(0) for e in (0,1)])
    return counts.reshape(2,len(genes),2,2,2),b[va,0].astype(int)


def direct(f):
    counts,origin=training_tables(f)
    n,g=origin.shape
    j=np.arange(g)[None,:]
    # Whole paths predicted directly from the same RNA, including through
    # across-gene empirical shrinkage conditional on origin status.
    grand=counts.sum(1,keepdims=True)+.5
    grand/=grand.sum((2,3,4),keepdims=True)
    marginal=counts.sum(0,keepdims=True)+.5
    marginal/=marginal.sum((2,3,4),keepdims=True)
    for a in (2.,8.,32.,128.):
        for b in (0.,.5,1.):
            s=counts+a*((1-b)*grand+b*marginal)
            s/=s.sum((2,3,4),keepdims=True)
            yield f"hier/{a}/{b}",s[origin,j].reshape(n,g,8)
    common=(counts.sum(0)+.5)
    common/=common.sum((1,2,3),keepdims=True)
    yield "population",np.broadcast_to(common.reshape(1,g,8),(n,g,8))
    for label,w in f[-1].items():
        est=(w@f[8].reshape(len(f[2]),-1)).reshape(n,g,8).clip(1e-6,None)
        est/=est.sum(2,keepdims=True)
        for a in (.1,.5):
            yield label+"/"+str(a), (1-a)*est+a*common.reshape(1,g,8)


def logodds(a):
    return np.log(a[...,1,:,1])+np.log(a[...,0,:,0])-np.log(a[...,1,:,0])-np.log(a[...,0,:,1])


def build_memory(base,lr):
    y=base.reshape(*base.shape[:2],2,2,2)
    mass=y.sum((2,4))
    left=y[:,:,1,:,:].sum(3)/mass
    right=y[:,:,:,:,1].sum(2)/mass
    r=np.exp(np.clip(lr,-12,12))
    lo=np.maximum(left+right-1,0);hi=np.minimum(left,right)
    for _ in range(32):
        z=(lo+hi)/2
        too_high=z*(1-left-right+z)>r*(left-z)*(right-z)
        hi=np.where(too_high,z,hi);lo=np.where(too_high,lo,z)
    z=(lo+hi)/2
    formed=np.empty_like(y)
    formed[:,:,1,:,1]=z*mass
    formed[:,:,1,:,0]=(left-z)*mass
    formed[:,:,0,:,1]=(right-z)*mass
    formed[:,:,0,:,0]=(1-left-right+z)*mass
    assert np.max(np.abs(formed.sum(2)-y.sum(2)))<1e-8
    assert np.max(np.abs(formed.sum(4)-y.sum(4)))<1e-8
    return formed.reshape(base.shape)


def params(f):
    ct,source=training_tables(f); g=ct.shape[1]
    totals=ct.sum(1,keepdims=True)+.5
    totals/=totals.sum((2,3,4),keepdims=True)
    for dep in (False,True):
        raw=ct if dep else ct.sum(0,keepdims=True)
        mean=totals if dep else (ct.sum((0,1),keepdims=True)+.5)
        mean=mean/mean.sum((2,3,4),keepdims=True)
        for strength in (4,24,100000):
            odds=logodds(raw+strength*mean+.001)
            for attenuation in (.5,1.):
                yield f"{int(dep)}/{strength}/{attenuation}",np.broadcast_to(odds*attenuation,(2,g,2))


def pick(scores):
    return min(scores,key=lambda k:t.groupscore(np.array(scores[k][0]),np.array(scores[k][1])))


def add(table,k,loss,groups):
    vals,gs=table.setdefault(k,([],[]));vals.extend(loss);gs.extend(groups)


def run(name):
    data=np.load(name+".npz");bag=data["bag"];groups=data["groups"].astype(str);ids=data["ids"].astype(str)
    if "role" in data:
        role=data["role"];tr=np.flatnonzero(role=="train");val=np.flatnonzero(role=="val")
        folds=[(tr,np.flatnonzero(role=="test"),[(tr,val)])]
    else:
        folds=[]
        iv=data["fold"]
        for fold in np.unique(iv):
            tr=np.flatnonzero(iv!=fold)
            folds.append((tr,np.flatnonzero(iv==fold),[(tr[iv[tr]!=f],tr[iv[tr]==f]) for f in np.unique(iv[tr])]))
    saved={};scores={};groups_out=[];configs=[]
    for i,(tr,te,inner) in enumerate(folds):
        cv=[t.setup(bag,u,v) for u,v in inner];direct_scores={};edge_scores={}
        for f in cv:
            for key,z in direct(f):
                add(direct_scores,key,t.loss(z,f[7]),groups[f[3]])
                add(edge_scores,key,t.loss(t.markov(z,f[5]),f[7]),groups[f[3]])
        dk=pick(direct_scores);ek=pick(edge_scores);grid={};nogen={}
        for f in cv:
            src=f[1][f[3],0].astype(int)
            base=dict(direct(f))[ek]
            for key,odds in params(f):
                lr=odds[src,np.arange(src.shape[1])[None,:]]
                score=t.loss(build_memory(base,lr),f[7])
                add(grid,key,score,groups[f[3]])
                if key.startswith("0/"):
                    add(nogen,key,score,groups[f[3]])
        mk=pick(grid);sk=pick(nogen)
        f=t.setup(bag,tr,te); direct_all=dict(direct(f));base=direct_all[ek]
        old=f[1][te,0].astype(int); idx=np.arange(old.shape[1])[None,:]
        h=dict(params(f));odds=h[mk][old,idx]
        joint=build_memory(base,odds)
        misplaced=build_memory(base,h[mk][1-old,idx])
        markov=t.markov(base,f[5])
        sd=h[sk][old,idx]
        methods={"memory":joint,"strong direct":direct_all[dk],"edge source direct":base,
                 "skip memory":markov,"source-independent memory":build_memory(base,sd),
                 "opposite-origin memory":misplaced}
        swap=[]
        for k in range(len(te)):
            valid=np.flatnonzero((groups[te]==groups[te[k]])&(np.arange(len(te))!=k))
            if not len(valid):valid=np.flatnonzero(np.arange(len(te))!=k)
            if len(valid):swap.append(build_memory(np.repeat(base[k:k+1],len(valid),axis=0),odds[valid]).mean(0))
            else:swap.append(joint[k])
        methods["swapped memory"]=np.stack(swap)
        saved[f"{i}/truth"]=f[7];saved[f"{i}/ids"]=ids[te];saved[f"{i}/gene"]=data["genes"][f[4]]
        for method,z in methods.items():
            scores.setdefault(method,[]).extend(t.loss(z,f[7]))
            saved[f"{i}/{method}"]=z
        configs.append([dk,ek,mk,sk]);groups_out.extend(groups[te])
    g=np.array(groups_out);unique=np.unique(g)
    means={k:np.array([np.mean(np.asarray(v)[g==unit]) for unit in unique]) for k,v in scores.items()}
    boot=np.random.default_rng(228).integers(len(unique),size=(10000,len(unique)))
    result={"study":name,"groups":unique.tolist(),"n":len(g),"NLL":{k:float(v.mean()) for k,v in means.items()},
            "group_NLL":{k:v.tolist() for k,v in means.items()},"interval_memory_minus":{k:np.quantile((means["memory"]-v)[boot].mean(1),[.025,.975]).tolist() for k,v in means.items()},
            "config":configs}
    np.savez_compressed(name+"-memory.npz",**saved)
    Path(name+"-memory.json").write_text(json.dumps(result,indent=2))
    print(name,result["NLL"],flush=True)


if __name__=="__main__":
    external()
    for name in sys.argv[1:]:
        run(name)
