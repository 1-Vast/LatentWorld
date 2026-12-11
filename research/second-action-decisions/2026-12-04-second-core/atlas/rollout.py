"""Fit the atlas transition and matched controls. No test target enters a forecast."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from atlas import basis, external


def linear(x, y, penalty):
    scale = max(float(np.square(x).sum()/max(len(x),1)),1e-8)
    return x.T @ np.linalg.solve(x@x.T + scale*penalty*np.eye(len(x)), y)


def predict(train, query, axes, duration, group, only=None):
    mu = train.mean(0)
    centered = train-mu
    src = query-mu[0]
    stage = list(np.diff(duration)/np.mean(np.diff(duration)))
    assert min(stage)>0
    def neighbors(i):
        ok = np.flatnonzero((group==group[i]) & (np.arange(len(group))!=i))
        return ok if len(ok) else np.flatnonzero(np.arange(len(group))!=i)
    def exchanged(v):
        delta = v-src
        means=[]
        for i in range(len(group)):
            other=neighbors(i)
            means.append(delta[other].mean(0) if len(other) else delta[i])
        return src + np.stack(means)
    def selected(family,key):
        return only is None or only.get(family)==key
    selected_direct = only is None or "direct" in only
    if selected_direct:
        x,y = centered[:,0], centered[:,2]
        gram=x@x.T
        cross=src@x.T
        scale=max(gram.diagonal().mean(),1e-10)
        sq=(gram.diagonal()[:,None]+gram.diagonal()[None,:]-2*gram).clip(0)
        sq2=((src*src).sum(1)[:,None]+gram.diagonal()[None,:]-2*cross).clip(0)
        bandwidth=max(float(np.median(sq[sq>1e-10])) if (sq>1e-10).any() else 1.,1e-10)
        for prior in (0.,.5,1.):
            residual=y-prior*x
            for method in ("linear","rbf","diagonal"):
                for lam in (.03,.3,3.,30.):
                    key=f"{method}/{prior}/{lam}"
                    if not selected("direct",key):
                        continue
                    if method=="diagonal":
                        gv=(x*x).mean(0)
                        w=(x*residual).mean(0)/(gv+lam*max(gv.mean(),1e-8))
                        change=src*w
                    else:
                        k=gram/scale if method=="linear" else np.exp(-sq/bandwidth)
                        q=cross/scale if method=="linear" else np.exp(-sq2/bandwidth)
                        change=q@np.linalg.solve(k+lam*np.eye(len(x)),residual)
                    yield "direct",key,mu[2]+prior*src+change
    all_bases=dict(axes)
    all_bases["temporal"]=np.linalg.svd(centered[:,:2].reshape(-1,src.shape[1]),full_matrices=False)[2][:8].T
    for label,p in all_bases.items():
        for rank in (2,8):
            u=p[:,:rank]
            for rate in (0.,.7,1.5):
                for lam in (.15,3.):
                    key=f"{rank}/{rate}/{lam}"
                    if not any(selected(fam,key) for fam in [label,label+" direct"]):
                        continue
                    drift=np.exp(-rate*np.array(stage))
                    inputs=[];outputs=[]
                    for i,dt in enumerate(stage):
                        inputs.append(centered[:,i]@u)
                        outputs.append((centered[:,i+1]-drift[i]*centered[:,i])/dt)
                    velocity=linear(np.vstack(inputs),np.vstack(outputs),lam)
                    def step(z,i):
                        return drift[i]*z+stage[i]*((z@u)@velocity)
                    if selected(label,key):
                        mid=step(src,0)
                        yield label,key,mu[2]+step(mid,1)
                        if only is not None and label=="donor":
                            yield "skip",key,mu[2]+step(src,1)
                            yield "swap",key,mu[2]+step(exchanged(mid),1)
                            yield "midpoint",key,mu[1]+mid
                    if selected(label+" direct",key):
                        carry=drift.prod()
                        end=linear(inputs[0],centered[:,2]-carry*centered[:,0],lam)
                        yield label+" direct",key,mu[2]+carry*src+(src@u)@end


def run(name):
    if name in ("Cuomo","Jerber"):
        z=np.load(Path("..")/(name+".npz"))
        y,genes,gs,times,role=z["bag"][:,:3].astype(float),z["genes"],z["groups"],z["time"][:3],z["role"]
    else:
        y,genes,gs,times,role=external(name)
    a=np.load("donor-tissue.npz")
    axis={g:i for i,g in enumerate(a["genes"])}
    v=a["x"][:,[axis[g] for g in genes]]
    proj={k:basis(v,a["donor"],a["tissue"],k) for k in ["donor","permuted","pca"]}
    def score(z,target):
        return np.sqrt(np.square(z-target).mean(axis=1))
    if role is not None:
        tr,va,te=[np.flatnonzero(role==s) for s in ("train","val","test")]
        folds=[(tr,te,[(tr,va)])]
    else:
        units=sorted(set(gs),key=lambda x:hashlib.sha256(("atlas-donor/"+x).encode()).digest())
        nfold=min(4,max(2,len(units)//2))
        f=np.array([units.index(g)%nfold for g in gs])
        folds=[]
        for s in range(nfold):
            tr,te=np.flatnonzero(f!=s),np.flatnonzero(f==s)
            ug=np.unique(gs[tr])
            inner=[(tr[gs[tr]!=g],tr[gs[tr]==g]) for g in ug]
            folds.append((tr,te,inner))
    arrays={}; results={}; outgroup=[]; configs=[]
    for i,(tr,te,inner) in enumerate(folds):
        assert not set(gs[tr])&set(gs[te])
        scores={}
        for u,w in inner:
            for fam,key,q in predict(y[u],y[w,0],proj,times,gs[w]):
                a1=scores.setdefault(fam,{}).setdefault(key,[])
                e=score(q,y[w,2])
                a1.extend(e[gs[w]==g].mean() for g in np.unique(gs[w]))
        best={k:min(keys,key=lambda q:np.mean(keys[q])) for k,keys in scores.items()}
        configs.append(best)
        arrays[f"{i}/truth"]=y[te,2];arrays[f"{i}/mid-truth"]=y[te,1]
        arrays[f"{i}/group"]=gs[te]
        for fam,key,q in predict(y[tr],y[te,0],proj,times,gs[te],best):
            arrays[f"{i}/{fam}"]=q
            results.setdefault(fam,[]).extend(score(q,y[te,1 if fam=="midpoint" else 2]))
        outgroup.extend(gs[te])
    groups=np.asarray(outgroup)
    units=np.unique(groups)
    end={fam:np.array([np.mean(np.asarray(vals)[groups==u]) for u in units]) for fam,vals in results.items()}
    boot=np.random.default_rng(537).integers(len(units),size=(10000,len(units)))
    report=dict(study=name,times=times.tolist(),genes=len(genes),units=units.tolist(),n=len(groups),
                mean_RMSE={k:float(q.mean()) for k,q in end.items()},group_RMSE={k:q.tolist() for k,q in end.items()},
                donor_minus_95={k:np.quantile((end["donor"]-q)[boot].mean(1),[.025,.975]).tolist()
                               for k,q in end.items() if k!="midpoint"},models=configs)
    np.savez_compressed(name+"-pred.npz",**arrays)
    Path(name+"-atlas.json").write_text(json.dumps(report,indent=2))
    print(name,report["mean_RMSE"],flush=True)


if __name__=="__main__":
    for s in sys.argv[1:]:
        run(s)
