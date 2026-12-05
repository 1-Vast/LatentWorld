"""Test whether measured drug actions carry more than overall response strength."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from continuation import prepare,folds,laws


def encode(d,tr,method):
    x,a,p,m,y,g,dose,rep=d
    u=p.reshape(len(p),2,-1).copy()
    mag=np.sqrt(np.square(u).mean(2))
    if method=="magnitude":out=mag
    elif method=="one axis":
        axes=[]
        for b in range(2):
            _,_,vt=np.linalg.svd(u[tr,b],full_matrices=False)
            axes.append(u[:,b]@vt[0]/np.sqrt(u.shape[2]))
        out=np.column_stack([mag,*axes])
    elif method=="per-drug shuffle":
        for drug in set(g):
            seed=int(hashlib.sha256(drug.encode()).hexdigest()[:8],16)
            order=np.random.default_rng(seed).permutation(u.shape[-1])
            u[g==drug]=u[g==drug][:,:,order]
        out=u.reshape(p.shape)
    else:out=p.copy()
    return (x,a,out,m,y,g,dose,rep)


def test(d,name):
    g=d[5];y=d[4];sc={};saved={};units=[];keys={}
    for i,(tr,te) in enumerate(folds(g)):
        units.extend(g[te]);saved[f"{i}/drug"]=g[te];saved[f"{i}/truth"]=y[te]
        for method in ("complete","magnitude","one axis","per-drug shuffle"):
            cv={}
            for a,b in folds(g[tr]):
                a,b=tr[a],tr[b];ds=encode(d,a,method)
                for (fam,k),q in laws(ds,a,b):
                    if fam not in ("direct nonlinear","shared time"):continue
                    e=np.sqrt(np.square(q-y[b]).mean(1))
                    cv.setdefault((fam,k),[]).extend(e[g[b]==t].mean() for t in set(g[b]))
            cfg={fam:min([k for f,k in cv if f==fam],key=lambda k:np.mean(cv[fam,k])) for fam in ("direct nonlinear","shared time")}
            keys[f"{i}/{method}"]=cfg;ds=encode(d,tr,method)
            for (fam,k),q in laws(ds,tr,te,selection=cfg):
                if fam not in cfg:continue
                lab=f"{fam}/{method}";sc.setdefault(lab,[]).extend(np.sqrt(np.square(q-y[te]).mean(1)))
                saved[f"{i}/{lab}"]=q
            if method=="complete":
                p=ds[2].copy();ok=[]
                for j in te:
                    peers=te[(g[te]!=g[j])&(d[6][te]==d[6][j])&(d[7][te]==d[7][j])]
                    if not len(peers):continue
                    # The swap does not use the target outcome. Rotate through names
                    # for a deterministic different chemical in this held fold.
                    order=np.argsort(g[peers]);peers=peers[order]
                    k=int(hashlib.sha256((g[j]+"swap").encode()).hexdigest()[:8],16)%len(peers)
                    p[j]=ds[2][peers[k]];ok.append(j)
                wrong=(*ds[:2],p,*ds[3:]);mask=np.isin(te,ok)
                for (fam,k),q in laws(wrong,tr,te,selection=cfg):
                    if fam not in cfg:continue
                    lab=f"{fam}/wrong chemical";e=np.sqrt(np.square(q-y[te]).mean(1));e[~mask]=np.nan
                    sc.setdefault(lab,[]).extend(e);saved[f"{i}/{lab}"]=q
                saved[f"{i}/legal"]=mask
    ids=np.array(units);order=np.unique(ids);rg=np.random.default_rng(289);boot=rg.integers(len(order),size=(5000,len(order)))
    per={k:np.array([np.nanmean(np.asarray(v)[ids==g]) for g in order]) for k,v in sc.items()}
    ci={k:np.nanquantile(np.nanmean((per[k.split("/")[0]+"/complete"]-v)[boot],axis=1),[.025,.975]).tolist() for k,v in per.items()}
    out=dict(mean={k:float(np.nanmean(v)) for k,v in per.items()},complete_minus=ci,
             valid_swap=int(np.isfinite(sc["shared time/wrong chemical"]).sum()),conditions=len(ids),drugs=len(order),configs=keys)
    Path(name+".json").write_text(json.dumps(out,indent=2));np.savez_compressed(name+"-pred.npz",**saved)
    print(name,out["mean"],flush=True)


if __name__=="__main__":test(prepare(sys.argv[2]),sys.argv[1])
