"""Whole-drug nested selection and factorial attribution across eight named genes."""
import itertools
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PANEL = HERE.parents[1]/"2026-12-01-server-rollout/dynamics/mixseq_transfer_panel.npz"
FACTORS = list(itertools.product((0,1),repeat=3))


def axes(h,pretrained):
    if not pretrained:
        return np.linalg.qr(np.random.default_rng(307).normal(size=(8,4)))[0]
    x = h.reshape(-1,8)
    z = (x-x.mean(0))/x.std(0).clip(min=.05)
    estimates = np.empty_like(z)
    for g in range(8):
        mask = np.arange(8)!=g
        a=z[:,mask]
        estimates[:,g]=a@np.linalg.solve(a.T@a+np.eye(7),a.T@z[:,g])
    return np.linalg.svd(estimates,full_matrices=False)[2][:4].T


def source_map(history,axis,changes,shuffle):
    spread = history[:,:-1].reshape(-1,8).std(0).clip(min=.05)
    states = ((history-history.reshape(-1,8).mean(0))/spread)@axis
    if 7 in changes:
        factor = states.reshape(-1,4).std(0).clip(.5,2)**.5
    else:
        factor = np.ones(4)
    states = states/factor
    x,y = states[:,:-1],states[:,1:]
    if 6 in changes:
        x,y = x[:,:1],y[:,:1]
    if shuffle:
        y = y[np.random.default_rng(820).permutation(len(y))]
    delta = y-x
    center_axis = 0 if 5 in changes else (0,1)
    x = (x-x.mean(center_axis,keepdims=True)).reshape(-1,4)
    delta = (delta-delta.mean(center_axis,keepdims=True)).reshape(-1,4)
    b = np.linalg.solve(x.T@x/len(x)+np.eye(4),x.T@delta/len(x))
    return b, factor, float(np.sqrt(np.mean(delta**2)))


def fit_predict(data,ids,query,changes,factors,maps,shuffle=False):
    src,rna,chem,drug,cell = [data[k] for k in ("source","rna","conditions","drug","cell")]
    rep,inherit,action=factors
    axis,prior,factor,source_rms = maps[rep,shuffle]
    x = src[ids]; delta = rna[ids]-x
    ref = x[np.unique(cell[ids],return_index=True)[1]] if 8 in changes else x
    spread = ref.std(0).clip(min=.05)
    # No treated held-out expression enters these fit or projection steps.
    scale_chem = chem[ids].std(0).clip(min=.05)
    chem_center = chem[ids].mean(0)
    def design(k):
        z = ((src[k]-ref.mean(0))/spread)@axis/factor
        a = action*(chem[k]-chem_center)/scale_chem
        parts = [z,a]
        if 4 in changes:
            parts.append((a[:,:,None]*z[:,None,:]).reshape(len(z),-1))
        return np.column_stack(parts)
    d,dq = design(ids),design(query)
    weight = np.ones(len(ids))
    if 3 in changes:
        _,idx,n=np.unique(drug[ids],return_inverse=True,return_counts=True)
        weight=1/n[idx];weight=weight/weight.mean()
    bm=np.average(delta,axis=0,weights=weight)
    target=((delta-bm)/spread)@axis/factor
    mu=np.average(d,axis=0,weights=weight)
    design0=d-mu
    initial=np.zeros((d.shape[1],4))
    strength=.25 if 1 in changes else 1.
    if 10 in changes:
        strength*=min(1,float(np.sqrt(np.mean(target**2)))/max(source_rms,1e-8))
    initial[:4]=inherit*strength*prior
    penalties=np.full(d.shape[1],.2 if 2 in changes else 1.)
    if 9 in changes:
        penalties[4:]*=5
    coef=np.linalg.solve((design0.T*weight)@design0/len(ids)+np.diag(penalties),
                         (design0.T*weight)@target/len(ids)+penalties[:,None]*initial)
    return src[query]+bm+(((dq-mu)@coef*factor)@axis.T)*spread


def metric(target,pred):
    return float(np.mean(np.sqrt(np.mean((target-pred)**2,axis=1))))


def run():
    with np.load(PANEL,allow_pickle=False) as f:
        data={k:np.array(f[k],dtype=float) if k in ("source","rna","conditions","jerber") else f[k] for k in f.files}
    drug=data["drug"];names=np.unique(drug);truth=data["rna"];h=data["jerber"]
    assert len(names)==7 and truth.shape==(594,8)
    records={}; forecasts={};cache={}
    def source(changes):
        # Only these three flags change the source transition fit.
        key=tuple(sorted(changes & {5,6,7}))
        if key not in cache:
            by={}
            for p in (0,1):
                ax=axes(h,p)
                for sh in (False,True):by[p,sh]=(ax,*source_map(h,ax,changes,sh))
            cache[key]=by
        return cache[key]
    for held in names:
        tr=np.flatnonzero(drug!=held); te=np.flatnonzero(drug==held)
        groups=np.unique(drug[tr])
        def development(flags):
            results={}
            for test in groups:
                q=tr[drug[tr]==test];i=tr[drug[tr]!=test]
                p=fit_predict(data,i,q,flags,(1,1,1),source(flags))
                results[str(test)]=metric(truth[q],p)
            return float(np.mean(list(results.values()))),results
        selected=set();best,by=development(selected);log=[dict(i=0,value=best,by=by)]
        for i in range(1,11):
            flags=selected|{i};v,by=development(flags);keep=v<best-1.e-12
            log.append(dict(i=i,parent=sorted(selected),candidate=sorted(flags),value=v,accept=keep,by=by))
            if keep:selected,best=flags,v
        scores={}
        def save(key,p):
            forecasts.setdefault(key,np.empty_like(truth))[te]=p
            scores[key]=metric(truth[te],p)
        for f in FACTORS:
            p=fit_predict(data,tr,te,selected,f,source(selected));save("".join(map(str,f)),p)
        save("shuffled",fit_predict(data,tr,te,selected,(1,1,1),source(selected),True))
        save("carry",data["source"][te])
        x=np.column_stack([data["source"],data["conditions"]])
        raw=data["rna"]-data["source"];m=x[tr].mean(0);s=x[tr].std(0).clip(min=.05)
        z=(x[tr]-m)/s;y=raw[tr];b=np.linalg.solve(z.T@z+len(tr)*np.eye(z.shape[1]),z.T@(y-y.mean(0)))
        save("full_direct",data["source"][te]+y.mean(0)+(x[te]-m)/s@b)
        records[str(held)]=dict(n=len(te),selected=sorted(selected),rounds=log,scores=scores)
    macro={method:float(np.mean([v["scores"][method] for v in records.values()])) for method in forecasts}
    np.savez_compressed(HERE/"predictions.npz",**forecasts)
    (HERE/"scores.json").write_text(json.dumps(dict(records=records,macro=macro),indent=2)+"\n",encoding="utf8")
    print(macro)


if __name__=="__main__":
    run()
