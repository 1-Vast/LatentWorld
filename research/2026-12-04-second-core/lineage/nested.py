"""Cross-time outcomes for two observations from an actual shared child lineage."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from structure import read
from native_lineage import CloneFateReference


FATES=np.array(["Failed","Others","Reprogrammed"])
WIDTHS=(.15,.6,2.)


def extract(days):
    df,x,genes=read()
    x=x.astype(float)
    x.data=np.log1p(x.data)
    # A mouse transcript can only enter through an unambiguous symbol match here.
    vocab=pd.read_csv("/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv",sep="\t")
    symbols=[v.upper() for v in genes];cnt=Counter(symbols)
    lookup=set(vocab.gene_symbol.str.upper())
    mask=[s in lookup and cnt[s]==1 for s in symbols]
    x=x[:,mask]
    def valid(s): return ~s.isin(["NA","","nan"])
    links=df[(df.day<=days[0])&valid(df.parent)&valid(df.child)].groupby("child").parent.agg(set)
    maps={k:next(iter(v)) for k,v in links.items() if len(v)==1}
    data=df[df.child.isin(maps)].copy()
    data["root"]=data.child.map(maps)
    conflict=valid(data.parent)&(data.parent!=data.root)
    excluded=int(conflict.sum())
    data=data[~conflict]
    rec=[];xs=[];ms=[];aa=[];bb=[];counts=[]
    for (parent,c),rows in data.groupby(["root","child"]):
        idx=[rows.index[rows.day==day].to_numpy() for day in days]
        if not all(len(i) for i in idx):
            continue
        xs.append(np.asarray(x[idx[0]].mean(axis=0)).ravel());ms.append(np.asarray(x[idx[1]].mean(axis=0)).ravel())
        n1,n2=[(df.fate.iloc[i].to_numpy()[:,None]==FATES).sum(0) for i in idx[2:]]
        aa.append(n1/n1.sum());bb.append(n2/n2.sum())
        rec.append((parent,c));counts.append([len(i) for i in idx])
    parents,children=np.array(rec).T
    return dict(x=np.stack(xs),m=np.stack(ms),a=np.stack(aa),b=np.stack(bb),p=parents,c=children,counts=np.array(counts),
                n_genes=int(sum(mask)),conflicts=excluded,days=days)


def weights(parents):
    counts=Counter(parents)
    w=np.array([1/counts[g] for g in parents])
    return w/w.sum()


def kernel(x,tr,te,tau):
    # No fitted PCA, normalization or bandwidth information from a validation group.
    var=x[tr].var(0)
    use=np.argsort(var)[-min(256,len(var)):]
    a=x[np.ix_(tr,use)];b=x[np.ix_(te,use)]
    norm=np.sqrt(np.maximum(var[use],np.median(var[use])*.2+1e-8))
    a=a/norm;b=b/norm
    kt=cdist(a,a,"sqeuclidean")
    d=cdist(b,a,"sqeuclidean")
    positive=kt[kt>0]
    radius=np.median(positive) if len(positive) else 1
    return -(d-d.min(axis=1,keepdims=True))/max(radius*tau,1e-12)


def softweights(logk,w):
    p=np.exp(logk)*w
    return p/p.sum(1,keepdims=True)


def joint(raw,a,b):
    # Batched matrix scaling preserves identical upstream future marginals.
    t=(raw+2e-4*np.einsum("ni,nj->nij",a,b)+1e-9).copy()
    for _ in range(100):
        t*=a[:,:,None]/t.sum(2,keepdims=True)
        t*=b[:,None,:]/t.sum(1,keepdims=True)
        if np.max(abs(t.sum(2)-a))<1e-8: break
    return t


def score(pred,a,b):
    return -(a[:,:,None]*b[:,None,:]*np.log(np.maximum(pred,1e-15))).sum((1,2))


def predict(d,tr,te):
    p,x,m,a,b=[d[k] for k in ("p","x","m","a","b")]
    w=weights(p[tr]);n=len(te)
    path=np.einsum("ni,nj->nij",a[tr],b[tr])
    parent_path=[];fq=[];late_parent=[]
    for g in sorted(set(p[tr])):
        ix=tr[p[tr]==g]
        parent_path.append(np.outer(a[ix].mean(0),b[ix].mean(0)))
        f=(a[ix].mean(0)+b[ix].mean(0))/2
        fq.append(np.outer(f,f))
        late_parent.append(b[ix].mean(0))
    base=softweights(kernel(x,tr,te,.6),w)
    first=(base@a[tr]+.01/3)/1.01;last=(base@b[tr]+.01/3)/1.01
    static=np.broadcast_to(w,(n,len(w)))
    states=b[tr]
    background=states.mean(0)+1e-5/3
    background/=background.sum()
    comp=np.vstack([.75*states+.25*background,background])
    # Exact mixture from the existing one-endpoint fit, with one vote per D0 root.
    pr=np.r_[.8*w,.2+1e-5];pr=pr/pr.sum()
    reference=(comp.T*pr)@comp
    native=CloneFateReference.fit(np.stack(late_parent))
    native_ref=(native.templates.T*native.weights)@native.templates
    def constant(z):return np.broadcast_to(z,(n,3,3))
    def mix(ww):return np.einsum("ni,ijk->njk",ww,path)
    raw={"independent":[np.einsum("ni,nj->nij",first,last)],
         "single endpoint reference":[constant(reference)],
         "native D0 endpoint reference":[constant(native_ref)],
         "fixed persistent preference":[constant(np.mean(fq,axis=0))],
         "parent path mixture":[constant(np.mean(parent_path,axis=0))],
         "child path mixture":[mix(static)],"direct joint":[],
         "propagated child state":[],"measured restart":[],"swapped link":[]}
    # Permutation is independent of RNA/outcomes, preserving training source weights.
    perm=np.arange(len(tr))
    for g in np.unique(p[tr]):
        ni=np.where(p[tr]==g)[0]
        perm[ni]=np.roll(ni,1)
    for width in WIDTHS:
        v=softweights(kernel(x,tr,te,width),w)
        h=softweights(kernel(m,tr,tr,width),w)
        measured=softweights(kernel(m,tr,te,width),w)
        raw["direct joint"].append(mix(v))
        raw["propagated child state"].append(mix(v@h))
        raw["swapped link"].append(mix(v@h[perm]))
        raw["measured restart"].append(mix(measured))
    return {k:[joint(z,first,last) for z in lst] for k,lst in raw.items()}


def folds(parents):
    # Deterministic balanced assignment at root level, independent of observations/outcomes.
    gs=sorted(set(parents),key=lambda s:hashlib.sha256(("nested-child-"+s).encode()).digest())
    return np.array([gs.index(p)%5 for p in parents])


def run(d,name):
    p,a,b=[d[k] for k in ("p","a","b")]
    idx=np.arange(len(p));fs=folds(p)
    models={};swapped_targets={}
    truth=np.einsum("ni,nj->nij",a,b)
    chosen=[];weights_pair=weights(p)
    swapidx=idx.copy();sibs=np.zeros(len(p),bool)
    for g in sorted(set(p)):
        members=idx[p==g]
        if len(members)>1:
            sibs[members]=True;swapidx[members]=np.roll(members,1)
    qswap=np.einsum("ni,nj->nij",a,b[swapidx])
    for hold in sorted(set(fs)):
        tr=idx[fs!=hold];te=idx[fs==hold]
        errs={}
        for inner in sorted(set(fs[tr])):
            basis=tr[fs[tr]!=inner];val=tr[fs[tr]==inner]
            for k,lst in predict(d,basis,val).items():
                if k not in errs:errs[k]=np.zeros(len(lst))
                errs[k]+=[weights(p[val])@score(z,a[val],b[val]) for z in lst]
        trained=predict(d,tr,te)
        selection={k:int(np.argmin(v)) for k,v in errs.items()}
        selection["swapped link"]=selection["propagated child state"]
        chosen.append(selection)
        for k,lst in trained.items():
            if k not in models:models[k]=np.zeros((len(p),3,3))
            models[k][te]=lst[selection[k]]
    for base in ("propagated child state","measured restart"):
        # Swap coupling among real siblings but retain the evaluated child's own marginals.
        orig=models[base]
        models["sister swap "+base]=joint(orig[swapidx],orig.sum(2),orig.sum(1))
    result={}
    for k,z in models.items():
        lv=score(z,a,b)
        item={"nll":float(weights_pair@lv),"root_nll":[float(lv[p==g].mean()) for g in sorted(set(p))]}
        if sibs.any():
            swloss=score(z,a,b[swapidx])
            item["siblings_nll"]=float(weights(p[sibs])@lv[sibs])
            item["same_minus_cross_truth_nll"]=float(weights(p[sibs])@(lv-swloss)[sibs])
        result[k]=item
    groups=sorted(set(p))
    uncertainty={}
    rng=np.random.default_rng(50082)
    boot=rng.integers(len(groups),size=(10000,len(groups)))
    for baseline,v in result.items():
        delta=np.array(result["propagated child state"]["root_nll"])-v["root_nll"]
        uncertainty[baseline]={"delta":float(delta.mean()),"ci95":np.quantile(delta[boot].mean(1),[.025,.975]).tolist()}
    raw_cov=float(weights_pair@((a[:,2]-sum(weights_pair*a[:,2]))*(b[:,2]-sum(weights_pair*b[:,2]))))
    out={"days":d["days"],"parents":len(groups),"children":len(p),"sibling_parents":len(set(p[sibs])),
         "sibling_children":int(sibs.sum()),"genes":d["n_genes"],"discarded_late_conflicting_cells":d["conflicts"],
         "rep_fate_temporal_covariance":raw_cov,"cells_by_time":d["counts"].sum(0).tolist(),
         "marginal_max_difference":float(max(np.max(abs(z.sum(ax)-models["independent"].sum(ax)))
                                              for z in models.values() for ax in (1,2))),
         "scores":result,"root_bootstrap_difference":uncertainty,"selected":chosen}
    np.savez_compressed(name+"-pred.npz",**models,actual=truth,swapped_outcomes=qswap,groups=p,child=d["c"],fold=fs,
                        counts=d["counts"],swapidx=swapidx,biological_siblings=sibs)
    Path(name+".json").write_text(json.dumps(out,indent=2))
    print(name,{q:out[q] for q in ("parents","children","sibling_parents","sibling_children","marginal_max_difference")},flush=True)
    print({k:round(v["nll"],6) for k,v in result.items()},flush=True)


if __name__=="__main__":
    for name,days in [("terminal",[12,15,21,28]),("early",[9,12,15,21])]:
        run(extract(days),name)
