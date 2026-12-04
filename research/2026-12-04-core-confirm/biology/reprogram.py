"""External iEP biology. Fit once per biological replicate and cross to the other."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

import forecast as fc
import triples


def prepare():
    with open("../iep.csv") as f:
        rows=list(csv.DictReader(f))
    assert len({r["cell.bc"] for r in rows}) == len(rows)
    ys=defaultdict(Counter)
    start={}
    for r in rows:
        if r["assay"]!="RNA":
            continue
        if r["day"]=="D3":
            start[r["cell.bc"]] = r["clone_id"]
        elif r["day"]=="D21":
            ys[r["clone_id"]][r["cell_type"]] += 1
    labels=sorted({c for ct in ys.values() for c in ct})
    gs=sorted({g for g in start.values() if sum(ys[g].values())>=2})
    ix={g:i for i,g in enumerate(gs)}
    group=np.array(gs)
    count=np.array([[ys[g][c] for c in labels] for g in gs])
    reads=Counter()
    expr=None
    genes=None
    raw=list(Path("complete").glob("*.h5"))
    assert len(raw)==9
    for fp in sorted(raw):
        prefix=fp.name.split("_")[1]
        with h5py.File(fp) as f:
            a=f["matrix"]
            new_genes=a["features/id"].asstr()[:]
            if genes is None:
                genes=new_genes
                expr=np.zeros((len(gs),len(genes)),np.float32)
            else:
                assert np.array_equal(genes,new_genes)
            bc=a["barcodes"].asstr()[:]
            lookup={prefix+"-"+b:i for i,b in enumerate(bc)}
            use=[(b,lookup[b],g) for b,g in start.items() if g in ix and b in lookup]
            x=sparse.csr_matrix((a["data"][:],a["indices"][:],a["indptr"][:]),shape=tuple(a["shape"][:][::-1]))
            x=x[[j for _,j,_ in use]].astype(np.float32)
            norm=sparse.diags(1e4/np.maximum(1,np.asarray(x.sum(1)).ravel()))@x
            norm.data=np.log1p(norm.data)
            agg=sparse.csr_matrix((np.ones(len(use)),([ix[g] for _,_,g in use],np.arange(len(use)))),shape=(len(gs),len(use)))
            expr+=(agg@norm).toarray()
            reads.update([g for _,_,g in use])
    expect=Counter(g for g in start.values() if g in ix)
    assert reads==expect
    expr/=np.array([reads[g] for g in gs])[:,None]
    metadata={}
    for hold in ("r1","r2"):
        train=np.array([not g.startswith(hold) for g in gs])
        top=np.argsort(-expr[train].mean(0),kind="stable")[:1024]
        sel=top[np.argsort(-expr[train][:,top].var(0),kind="stable")[:128]]
        name="iEP-hold-"+hold
        np.savez_compressed(name+".npz",x=expr[:,sel],y=count/count.sum(1)[:,None],future_n=count.sum(1),
                            group=group,split=np.where(train,"train","test"),classes=np.array(labels),source_n=np.array([reads[g] for g in gs]),gene_index=sel)
        metadata[name]={"train":int(train.sum()),"test":int((~train).sum()),"genes":genes[sel].tolist(),"early_mapped":int(sum(reads.values())),"labels":labels}
    Path("input-summary.json").write_text(json.dumps(metadata,indent=2))


def mixture_competitor(name):
    x,y,split,ids,cls=fc.load(name)
    tr=np.where(split!="test")[0]
    te=np.where(split=="test")[0]
    fr=np.array([int(fc.hashlib.sha256(("clone-v1-"+str(g)).encode()).hexdigest()[:12],16)%4 for g in ids])
    folds=[(tr[fr[tr]!=f],tr[fr[tr]==f]) for f in range(4)]
    _,ptr,p,_,_=fc.fitted(x,y.sum(2),tr,te,folds)
    # Finite mixture of Dirichlet laws; within-template dispersion has its own strength.
    # For a pair this is a convex mixture with diag(p), leaving p exact.
    settings=[(b,m,r) for b in (0,.1,.25,.5) for m in (.005,.05,.2,.6) for r in (0,.1,.25,.5)]
    scores={t:0. for t in settings}
    for f in range(4):
        a=np.where(fr[tr]!=f)[0]
        v=np.where(fr[tr]==f)[0]
        base={}
        di=ptr[v,:,None]*np.eye(len(cls))
        for b,m,r in settings:
            if (b,m) not in base:
                base[b,m]=fc.covariance_model(ptr[v],y[tr[a]],b,m,False)
            q=(1-r)*base[b,m]+r*di
            scores[b,m,r]+=fc.loss(y[tr[v]],q).sum()
    b,m,r=min(scores,key=scores.get)
    q=(1-r)*fc.covariance_model(p,y[tr],b,m,False)+r*p[:,:,None]*np.eye(len(cls))
    a=np.load(name+"-pred.npz")
    assert np.array_equal(a["group"],ids[te])
    diff=fc.loss(y[te],a["balanced fate cloud"])-fc.loss(y[te],q)
    boot=np.random.default_rng(707).integers(len(te),size=(10000,len(te)))
    np.savez_compressed(name+"-mixture.npz",group=ids[te],q=q)
    return {"n":len(te),"NLL":float(fc.loss(y[te],q).mean()),"config":[b,m,r],
            "candidate_minus_mixture":[float(diff.mean()),*np.quantile(diff[boot].mean(1),[.025,.975]).tolist()]}


if __name__=="__main__":
    import os
    os.chdir("reprogramming")
    fc.ROOT=Path(".")
    prepare()
    out={}
    for name in ("iEP-hold-r1","iEP-hold-r2"):
        out[name]=fc.evaluate(name)
        Path("scores.json").write_text(json.dumps(out,indent=2))
    for fn,fnc in (("mixture-scores.json",mixture_competitor),("triple-scores.json",triples.evaluate)):
        out={}
        for name in ("iEP-hold-r1","iEP-hold-r2"):
            out[name]=fnc(name)
            print(name,fn,out[name].get("NLL"),flush=True)
            Path(fn).write_text(json.dumps(out,indent=2))
