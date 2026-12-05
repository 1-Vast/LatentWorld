"""Predict open-loop RNA innovations in midpoint directions supported on both sides."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"atlas"))
from atlas import external, CORPUS


def ordered(groups):
    return sorted(set(groups),key=lambda q:hashlib.sha256(("two-sided/"+q).encode()).digest())


def splits(g):
    units=ordered(g)
    k=min(4,len(units))
    ix=np.array([units.index(v)%k for v in g])
    return [(np.flatnonzero(ix!=i),np.flatnonzero(ix==i)) for i in range(k)]


def direct(x,y,q,key):
    x0,y0=x.mean(0),y.mean(0)
    a,b=x-x0,q-x0
    mode,lam,prior=key
    yy=y-y0-prior*a
    gram=a@a.T
    cross=b@a.T
    if mode=="diag":
        v=(a*a).mean(0)
        fit=(a*yy).mean(0)/(v+lam*max(v.mean(),1e-10))
        return y0+prior*b+b*fit
    if mode=="rbf":
        dist=(gram.diagonal()[:,None]+gram.diagonal()[None,:]-2*gram).clip(0)
        bandwidth=max(1e-8,float(np.median(dist[dist>0])) if (dist>0).any() else 1.)
        gram=np.exp(-dist/bandwidth)
        cross=np.exp(-((b*b).sum(1)[:,None]+(a*a).sum(1)-2*cross).clip(0)/bandwidth)
    else:
        s=max(gram.diagonal().mean(),1e-8)
        gram,cross=gram/s,cross/s
    return y0+prior*b+cross@np.linalg.solve(gram+lam*np.eye(len(a)),yy)


def loss(z,y):
    return np.sqrt(np.square(z-y).mean(1))


def group_loss(e,g):
    return np.mean([e[g==k].mean() for k in set(g)])


def choose_direct(data,g):
    if len(set(g))<2:
        return ("linear",3.,.5)
    score={}
    for mode in ("diag","rbf","linear"):
        for lam in (.1,1.,10.):
            for prior in (0.,.5,1.):
                key=mode,lam,prior
                es=np.zeros(len(g))
                for u,v in splits(g):
                    es[v]=loss(direct(data[u,0],data[u,2],data[v,0],key),data[v,2])
                score[key]=group_loss(es,g)
    return min(score,key=score.get)


def reference(x,y,q):
    a=x-x.mean(0)
    v=np.clip((a*(y-y.mean(0))).sum()/max(np.square(a).sum(),1e-12),0,1)
    return y.mean(0)+v*(q-x.mean(0))


def pos_root(m):
    eig,vec=np.linalg.eigh((m+m.T)*.5)
    return (vec*np.sqrt(np.maximum(eig,0)))@vec.T


def curves(t,gt,q,gq):
    x,m,y=t.transpose(1,0,2)
    key=choose_direct(t,gt)
    base=direct(x,y,q,key)
    yield ("baseline","identity"),base
    if len(set(gt))<2:
        for kind in ("filter","first only","future only","plain","extra direct"):
            yield (kind,"zero"),base
        return
    measured=np.zeros_like(m); inferred=np.zeros_like(m); late=np.zeros_like(y)
    for u,v in splits(gt):
        r=reference(x[u],m[u],x[v])
        measured[v]=m[v]-r
        inferred[v]=direct(x[u],m[u],x[v],("linear",1.,.5))-r
        late[v]=y[v]-direct(x[u],y[u],x[v],key)
    _,s,vt=np.linalg.svd(measured-measured.mean(0),full_matrices=False)
    rr=max(1,min(16,int((s>1e-8).sum())))
    v=vt[:rr].T
    scale=np.maximum(s[:rr]/np.sqrt(len(x)),.01)
    a=measured@v/scale; p=inferred@v/scale
    test=(direct(x,m,q,("linear",1.,.5))-reference(x,m,q))@v/scale
    cross=p.T@a
    pred=cross.T@cross
    cross=a.T@late
    fut=cross@cross.T
    root=pos_root(pred)
    both=root@fut@root
    swapped=np.empty_like(test)
    for i in range(len(q)):
        keep=(gq==gq[i]);keep[i]=False
        if not keep.any():
            keep=np.arange(len(q))!=i
        swapped[i]=test[keep].mean(0) if keep.any() else test[i]
    for label,mat in (("filter",both),("first only",pred),("future only",fut),("plain",np.diag(np.arange(rr,0,-1)))):
        _,vec=np.linalg.eigh((mat+mat.T)*.5)
        for rank in (1,4,12):
            h=vec[:,::-1][:,:rank]
            aa=a@h
            mapping=np.linalg.solve(aa.T@aa+len(a)*np.eye(aa.shape[1]),aa.T@late)
            for gain in (.25,1.):
                tag=f"{rank}/{gain}"
                yield (label,tag),base+gain*(test@h)@mapping
                if label=="filter":
                    yield ("swap",tag),base+gain*(swapped@h)@mapping
        yield (label,"zero"),base
    yield ("swap","zero"),base
    for k in (("diag",.1,0.),("rbf",1.,0.),("linear",1.,0.)):
        correction=direct(x,late,q,k)
        for gain in (.25,1.):
            yield ("extra direct",k[0]+str(gain)),base+gain*correction
    yield ("extra direct","zero"),base


def exercise(arm):
    with gzip.open("exercise-meta.gz","rt") as f:
        records=[r for r in csv.reader(f,delimiter="\t") if r and r[0].startswith("!Sample_")]
    title=next(r[1:] for r in records if r[0]=="!Sample_title")
    def col(field):
        return [a.split(": ",1)[1] for a in next(r[1:] for r in records if r[0]=="!Sample_characteristics_ch1" and r[1].startswith(field+": "))]
    df=pd.read_csv("author-counts.gz",index_col=0)
    roles,clock,people=col("group2"),col("timepoint"),col("subject")
    t=("PRE","3h","24h")
    who=sorted({person for group,person in zip(roles,people) if group==arm})
    rows=[]; units=[]; samples=[]
    panel=pd.read_csv(CORPUS/"catalog/genes.tsv",sep="\t")
    axis={str(s).split(".")[0]:i for i,s in enumerate(df.index)}
    gene_col="gene_id" if len(set(panel.gene_id)&axis.keys())>1000 else "gene_symbol"
    gene=[(row.gene_id,axis[getattr(row,gene_col)]) for row in panel.itertuples() if getattr(row,gene_col) in axis]
    assert len(gene)>1000, (df.columns[:5],df.index[:5])
    for person in who:
        ii=[[i for i in range(len(title)) if (roles[i],people[i],clock[i])==(arm,person,h)] for h in t]
        if not all(len(a)==1 for a in ii):
            continue
        cols=[title[a[0]].split("_",1)[1] for a in ii]
        assert all(c in df for c in cols), (cols,df.columns[:8])
        xx=df.iloc[[j for g,j in gene]][cols].to_numpy(float).T
        assert np.isfinite(xx).all() and (xx>=0).all()
        rows.append(np.log1p(xx))
        units.append(person);samples.append(cols)
    Path(arm+"-samples.json").write_text(json.dumps(dict(groups=units,samples=samples),indent=2))
    return np.stack(rows),[g for g,j in gene],np.array(units),np.array([0,3,24]),None


def run(name):
    if name in ("Cuomo","Jerber"):
        z=np.load(Path("..")/(name+".npz"))
        y,genes,g,time,role=z["bag"][:,:3].astype(float),z["genes"],z["groups"],z["time"][:3],z["role"]
    elif name in ("RE","CTRL"):
        y,genes,g,time,role=exercise(name)
    else:
        y,genes,g,time,role=external(name)
    if role is not None:
        u,w,v=[np.flatnonzero(role==s) for s in ("train","val","test")]
        folds=[(u,v,[(u,w)])]
    else:
        folds=[(u,v,[(u[a],u[b]) for a,b in splits(g[u])]) for u,v in splits(g)]
    pred={}; choices=[]; tbl={}; out=[]
    for j,(tr,te,inner) in enumerate(folds):
        cv={}
        for a,b in inner:
            for key,q in curves(y[a],g[a],y[b,0],g[b]):
                if key[0]!="swap":
                    es=loss(q,y[b,2])
                    cv.setdefault(key,[]).extend(es[g[b]==gg].mean() for gg in set(g[b]))
        chosen={f:min((k for ff,k in cv if ff==f),key=lambda k:np.mean(cv[f,k])) for f,k in cv}
        chosen["swap"]=chosen["filter"]
        choices.append(chosen)
        for (f,k),q in curves(y[tr],g[tr],y[te,0],g[te]):
            if k==chosen[f]:
                pred[f"{j}/{f}"]=q
                tbl.setdefault(f,[]).extend(loss(q,y[te,2]))
        pred[f"{j}/truth"]=y[te,2];pred[f"{j}/units"]=g[te];out.extend(g[te])
    ug=np.unique(out);groups=np.array(out)
    per={k:np.array([np.asarray(v)[groups==u].mean() for u in ug]) for k,v in tbl.items()}
    boot=np.random.default_rng(112).integers(len(ug),size=(10000,len(ug)))
    report={"study":name,"time":time.tolist(),"units":ug.tolist(),"genes":len(genes),"n":len(groups),
            "RMSE":{k:float(v.mean()) for k,v in per.items()},"paired_interval":{k:np.quantile((per["filter"]-v)[boot].mean(1),[.025,.975]).tolist() for k,v in per.items()},
            "by_unit":{k:v.tolist() for k,v in per.items()},"models":choices}
    Path(name+"-result.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(name+"-forecasts.npz",**pred)
    print(name,report["RMSE"],flush=True)


if __name__=="__main__":
    for name in sys.argv[1:]:
        run(name)
