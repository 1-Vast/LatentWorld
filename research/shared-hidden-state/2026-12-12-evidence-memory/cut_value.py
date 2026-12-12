"""Equal training origins for readouts with or without measured intermediates."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from direction_baselines import PENALTIES,_fitted,_rbf,_standardize,_targets,predict
from direction_fit import FOLDS,ROOT,SEEDS,packets,sha,write
from direction_predict import packdir,verify
from direction_score import cosine,read
from direction_summary import save


def training(name,j):
    train=packets(name,j,'train')
    keep=(train['n']>0).all(1)
    return {k:v[keep] for k,v in train.items()}


def fit(tr,x,q,method):
    a,test=x.astype(float),q.astype(float)
    y,n,c=tr['y'].astype(float),tr['n'],tr['counts']
    base,_,observed,freq=_targets(a[:,:128],y,n,c,test[:,:128])
    A,B=_standardize(a,test)
    design=[(A,B)] if method=='ridge' else _rbf(A,B)
    return _fitted(design,y,n,observed,freq,base,PENALTIES)


def combine(r):
    return dict(keys=np.array(list(r)),
                y=np.stack([p['y'][:,1] for p in r.values()]),
                p=np.stack([p['p'] for p in r.values()]))


def frozen(name,j,n):
    z={}
    for s in SEEDS:
        f=read(packdir(name,j,'blind')/f'{s}.npz')
        for k in ('Ta','Da'):
            z[f'{k}_{s}']=f['y'][list(f['names']).index(k),:,0,:128]
            assert z[f'{k}_{s}'].shape==(n,128)
    return z


def blind(name,j,method):
    tr=training(name,j)
    x=packets(name,j,'query')['x']
    pred=predict(tr,dict(x=x))
    paths={'mean':pred['mean'],'direct':pred[method]}
    n=len(x)
    cut=tr['y'][:,0,:128]
    options=dict(constant=np.broadcast_to(cut.astype(float).mean(0),(n,128)),
                 predicted=pred[method]['y'][:,0,:128],**frozen(name,j,n))
    result=fit(tr,cut,np.concatenate(list(options.values())),method)
    for i,key in enumerate(options):
        paths[key]={k:v[i*n:(i+1)*n] for k,v in result.items()}
    both=np.c_[tr['x'],cut]
    paths['both_predicted']=fit(tr,both,np.c_[x,options['predicted']],method)
    return combine(paths)


def observed(name,j,method):
    tr=training(name,j)
    obs=packets(name,j,'observe')
    idx=np.flatnonzero(obs['available'])
    q=packets(name,j,'query')['x'][idx]
    middle=obs['y'][idx]
    cut=tr['y'][:,0,:128]
    paths=dict(measured=fit(tr,cut,middle,method),
               both_measured=fit(tr,np.c_[tr['x'],cut],np.c_[q,middle],method))
    paths['swapped']={k:np.roll(v,1,axis=0) for k,v in paths['measured'].items()}
    return dict(idx=idx,**combine(paths))


def close(name,tier):
    root=ROOT/name/'cut'/tier
    root.mkdir(parents=True,exist_ok=True)
    files={}
    for j in range(FOLDS[name]):
        for method in ('rbf','ridge'):
            path=root/f'{j}-{method}.npz'
            f=blind if tier=='blind' else observed
            np.savez_compressed(path,**f(name,j,method))
            files[str(path)]=sha(path)
    write(root/'seal.json',files)


def check(name,tier):
    root=ROOT/name/'cut'/tier
    files=json.loads((root/'seal.json').read_text())
    assert len(files)==2*FOLDS[name] and all(sha(k)==v for k,v in files.items())


def score(name,j,method):
    root=ROOT/name/'cut'
    a,b=[read(root/k/f'{j}-{method}.npz') for k in ('blind','observed')]
    tr=training(name,j)
    center=tr['y'][:,1,:128].astype(float).mean(0)
    d=packets(name,j,'score')
    i=b['idx']
    np.testing.assert_array_equal(i,np.flatnonzero(d['n'][:,0]>0))
    keep=d['n'][i,1]>0
    ii=i[keep]
    y=d['y'][ii,1].astype(float)
    freq=d['counts'][ii]/d['n'][ii,1:2]
    out=[]
    for f,index in ((a,ii),(b,keep)):
        for key,values,pr in zip(f['keys'],f['y'],f['p']):
            v=values[index]
            p=pr[index]
            term=(v-y)**2
            assert (p>0).all()
            out.append(pd.DataFrame(dict(model=key.split('_')[0] if key.startswith(('Ta_','Da_')) else key,
                ntrain=len(tr['x']),fold=j,method=method,row=d['row'][ii],component=d['component'][ii],
                mse=term[:,:128].mean(1),secondary=term[:,128:].mean(1),
                future=cosine(v[:,:128]-center,y[:,:128]-center),
                ce=-(np.log(p)*freq).sum(1))))
    return pd.concat(out).groupby(['row','model','component','ntrain','fold','method'],as_index=False).mean()


def summary(name):
    df=pd.concat([score(name,j,m) for j in range(FOLDS[name]) for m in ('rbf','ridge')])
    out=[]
    comparisons=[('measured','direct'),('both_measured','direct'),('measured','swapped'),
                 ('measured','predicted'),('predicted','constant'),('predicted','direct'),
                 ('Ta','direct'),('Ta','constant'),('Da','direct'),('both_predicted','direct')]
    contrasts=[]
    for m,d in df.groupby('method'):
        for label in ['all',*range(FOLDS[name])]:
            sub=d if label=='all' else d[d.fold==label]
            for k,part in sub.groupby('model'):
                out.append(dict(fold=label,method=m,model=k,n=len(part),train_min=int(part.ntrain.min()),
                           train_max=int(part.ntrain.max()),**part[['mse','ce','secondary','future']].mean().to_dict()))
        for key in ['mse','ce']:
            wide=d.pivot(index=['row','component','fold'],columns='model',values=key)
            assert not wide.isna().any().any()
            labels,inv=np.unique(wide.index.get_level_values('component'),return_inverse=True)
            if name=='biddy':
                n=len(labels)
                w=np.random.default_rng(129).multinomial(n,np.ones(n)/n,10000)
                weight=w/(w@np.bincount(inv))[:,None]
            for a,b in comparisons:
                diff=wide[a]-wide[b]
                interval=[np.nan,np.nan]
                if name=='biddy':
                    interval=np.quantile(weight@np.bincount(inv,weights=diff.values),[.025,.975])
                contrasts.append(dict(method=m,metric=key,a=a,b=b,n=len(diff),a_minus_b=diff.mean(),
                    lower=interval[0],upper=interval[1],
                    **{'fold'+str(j):g.mean() for j,g in diff.groupby(level='fold')}))
    save(out,name,'cut')
    save(contrasts,name,'cut_contrasts')


if __name__=='__main__':
    name=sys.argv[1]
    verify(name,'blind')
    close(name,'blind')
    check(name,'blind')
    close(name,'observed')
    check(name,'observed')
    summary(name)
