"""Post hoc signed correspondence and anchor diagnostics, with all forecasts frozen."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from direction_fit import FOLDS,SEEDS,packets,write
from direction_predict import packdir,verify
from direction_score import read
from direction_summary import aggregate,read as rows,save


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)


def aligned(x,y,p,m,key):
    """All admissible wrong endpoints in the fold. No predictor is refitted."""
    n,g=x.shape
    a=unit(p-x)
    baseline=unit(m-x)
    b=unit(y-x)
    good=(key[:,None]!=key[None,:])
    count=good.sum(1)
    ref=good/np.maximum(count,1)[:,None]
    alt=ref@y
    # Sum unit(y_j-x_i) without materializing an n x n x genes array.
    norm=np.sqrt(np.maximum(((x*x).sum(1)[:,None]+(y*y).sum(1)-2*x@y.T),0.))
    weights=ref/np.maximum(norm,1.e-12)
    bad=weights@y-weights.sum(1)[:,None]*x
    delta=p-m
    def dot(v,w):
        return np.sum(v*w,axis=-1)
    score=dot(a-baseline,b-bad)
    expanded=dot(a,b)-dot(a,bad)-dot(baseline,b)+dot(baseline,bad)
    np.testing.assert_allclose(score,expanded,atol=1.e-12,rtol=1.e-12)
    signal=2*dot(delta,y-m)/g
    cost=dot(delta,delta)/g
    np.testing.assert_allclose(signal-cost,(dot(y-m,y-m)-dot(p-y,p-y))/g,atol=1.e-12)
    return dict(cos=dot(a,b),wrong=dot(a,bad),specific=score,signal=signal,cost=cost,
                net=signal-cost,matching=2*dot(delta,y-alt)/g,peers=count)


def conditional(x,y,p,m,groups,recovered):
    full=aligned(x,y,p,m,groups)
    whole=np.full(len(x),np.nan)
    strata=np.digitize(recovered,[2,5,20])
    for b in np.unique(strata):
        i=np.flatnonzero(strata==b)
        if len(np.unique(groups[i]))>1:
            values=aligned(x[i],y[i],p[:,i],m,groups[i])
            whole[i]=values['specific'].mean(0)
    assert np.all(full.pop('peers')>0)
    return dict(**{k:v.mean(0) for k,v in full.items()},same_size=whole)


def subspace(raw,lower):
    if lower is None:
        lifted=raw
    else:
        u,s,_=np.linalg.svd(lower,full_matrices=False)
        if s[2]<=s[0]*1.e-12:
            return np.full((3,128),np.nan)
        lifted=u[:,:3].T@raw
    _,s,v=np.linalg.svd(lifted,full_matrices=False)
    if s[2]<=s[0]*1.e-12:
        return np.full((3,128),np.nan)
    return v[:3]


def local(train,x,y,mean,zt,zq,idx):
    bank=train.astype(float)
    pca=np.linalg.svd(bank-bank.mean(0),full_matrices=False)[2][:12].T
    random=np.linalg.qr(np.random.default_rng(27013).normal(size=(128,12)))[0]
    scores=[]
    for i,q,target in zip(idx,x,y):
        diff=bank-q
        d2=np.einsum('ij,ij->i',diff,diff)
        near=np.argsort(d2,kind='stable')[:16]
        weights=np.exp(-d2[near]/max(d2[near[-1]],1.e-14))
        weights/=weights.sum()
        root=np.sqrt(weights[:,None])
        delta=diff[near]
        h=weights@delta
        zs=zt[:,near]-zq[:,i,None,:]
        def cover(basis):
            m=unit(np.stack((target-q,target-mean,mean-q)))
            return ((m@basis.T)**2).sum(1)
        result={'center'+k:v for k,v in zip(('d','f','m'),cover(unit(h)[None]))}
        for center in (False,True):
            raw=root*(delta-h if center else delta)
            lower=root*(zs-(weights@zs)[:,None,:] if center else zs)
            for label,v in (('raw',[None]),('pca',[raw@pca]),('random',[raw@random]),('Ta',lower)):
                cov=np.mean([cover(subspace(raw,w)) for w in v],0)
                for k,value in zip(('d','f','m'),cov):
                    result[('local_' if center else 'anchor_')+label+'_'+k]=value
        scores.append(result)
    return scores


def crosscheck(name):
    independent=json.loads(Path(f'evidence/{name}_independent.json').read_text())
    df=pd.read_csv(f'evidence/{name}_direction.csv')
    keys=dict(mid_mse='mse12',end_mse='mseend',ce='ce',cos='cosend')
    deltas=[]
    items=dict(independent['folds'],all=independent['overall'])
    for j,b in items.items():
        for m,metrics in b['scores'].items():
            r=df[(df.tier=='blind')&(df.fold==j)&(df.method==m)]
            assert len(r)==1
            for k,metric in keys.items():
                deltas.append(abs(float(r.iloc[0][metric])-metrics[k]))
    assert np.isfinite(deltas).all() and max(deltas)<1.e-10,max(deltas)
    return dict(compared=len(deltas),max_abs=max(deltas))


def summarize(items):
    data=pd.concat(items,ignore_index=True)
    keys=[k for k in data if k not in ('fold','row','method','time')]
    out=[]
    for (method,t),d in data.groupby(['method','time']):
        for fold in ['all']+list(sorted(d.fold.unique())):
            v=d if fold=='all' else d[d.fold==fold]
            extra=dict(matched=v.same_size.notna().sum()) if 'same_size' in v else {}
            out.append(dict(fold=fold,method=method,time=t,n=len(v),**extra,**v[keys].mean().to_dict()))
    return out


def main(name):
    report=crosscheck(name)
    verify(name,'blind')
    signed=[]
    geom=[]
    for j in range(FOLDS[name]):
        tr,q,d=[packets(name,j,k) for k in ('train','query','score')]
        folder=packdir(name,j,'blind')
        values={}
        zt,zq=[],[]
        for file in ['fixed',*SEEDS]:
            f=read(folder/f'{file}.npz')
            if file!='fixed':
                zt.append(f['Ta_train'].astype(float))
                zq.append(f['Ta_z'].astype(float))
            for key,y in zip(f['names'],f['y']):
                if key in ('D','Da','T','Ta','Trev','Tswap','Ta_clear','mean','rbf','ridge','drift','S','R'):
                    values.setdefault(key,[]).append(y[:,:,:128].astype(float))
        zt,zq=map(np.stack,(zt,zq))
        for t,time in enumerate(('mid','end')):
            idx=np.flatnonzero(d['n'][:,t]>0)
            x=q['x'][idx].astype(float)
            y=d['y'][idx,t,:128].astype(float)
            mean=tr['y'][tr['n'][:,t]>0,t,:128].astype(float).mean(0)
            for method,a in values.items():
                p=np.stack(a)[:,idx,t]
                if method=='mean':
                    np.testing.assert_allclose(p[0],np.broadcast_to(mean,p[0].shape),atol=1.e-6)
                    p[:]=mean
                r=conditional(x,y,p,mean,d['component'][idx],d['n'][idx,t])
                signed.append(pd.DataFrame(dict(fold=j,row=d['row'][idx],method=method,time=time,**r)))
            h=local(tr['x'],x,y,mean,zt,zq,idx)
            geom.append(pd.DataFrame(h).assign(fold=j,row=d['row'][idx],method='Ta',time=time))
        print(j,flush=True)
    a,b=summarize(signed),summarize(geom)
    g=pd.read_csv(f'evidence/{name}_geometry.csv')
    for r in b:
        t='12' if r['time']=='mid' else 'end'
        orig=g[(g.tier=='blind')&(g.method=='Ta')&(g.fold==str(r['fold']))].iloc[0]
        for label in ('raw','pca','random','Ta'):
            key='z0' if label=='Ta' else label
            np.testing.assert_allclose(orig[f'coverage{t}_{key}'],r[f'anchor_{label}_d'],atol=1.e-9)
    save(a,name,'specific')
    save(b,name,'centering')
    if name=='biddy':
        old=read('studies/biddy_links.npz')
        df=aggregate(rows(name,'loss'))
        df=df[(df.tier=='blind')&(~old['linked_ever'][df.row])]
        keep=df.method.isin(['T','Ta','D','Da','Tswap','Ta_external','Ta_clear','rbf','mean'])
        sub=df[keep].groupby('method')
        report['without_any_old_crossing']=dict(metrics=sub[['mse12','mseend','ce']].mean().to_dict(),
                                                counts=sub[['mse12','mseend']].count().to_dict())
    write('evidence/'+name+'_verified.json',report)


if __name__=='__main__':
    main(sys.argv[1])
