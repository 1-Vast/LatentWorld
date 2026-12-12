"""Frozen-state head comparison and an exact affine lower bound for forecast error."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from direction_baselines import PENALTIES,_fitted,_rbf,_standardize,_targets
from direction_fit import FOLDS,SEEDS,TIMES,ROOT,packets,advance,restore,scaling,sha,tensor,write
from direction_predict import packdir,verify
from direction_score import read
from direction_summary import save


MODELS=('D','Da','T','Ta')


def baselines(train):
    x=train['x'].astype(float)
    pca=np.linalg.svd(x-x.mean(0),full_matrices=False)[2][:12].T
    random=np.linalg.qr(np.random.default_rng(27013).standard_normal((128,12)))[0]
    return pca,random


def heads(tr,x,q):
    a,b=_standardize(x.astype(float),q.astype(float))
    y=tr['y'].astype(float)
    n,c=tr['n'],tr['counts'].astype(float)
    common,_,measured,freq=_targets(tr['x'].astype(float),y,n,c,q.astype(float))
    for key,features in (('ridge',[(a,b)]),('rbf',_rbf(a,b))):
        yield key,_fitted(features,y,n,measured,freq,common,PENALTIES)


def pack(name,j):
    return ROOT/name/'readout'/str(j)


@torch.no_grad()
def fit(name,j):
    tr,q=[packets(name,j,k) for k in ('train','query')]
    folder=pack(name,j)
    folder.mkdir(parents=True,exist_ok=True)
    xscale,_,_=scaling(tr)
    xtrain=tr['x'].astype(float)
    xquery=q['x'].astype(float)
    a,b=[tensor((v-xscale[0])/xscale[1]) for v in (xtrain,xquery)]
    pca,random=baselines(tr)
    raw=read(packdir(name,j,'blind')/'fixed.npz')
    for seed in (0,*SEEDS):
        preds={}
        def compute(key,x,y):
            for head,r in heads(tr,x,y):
                preds[key+'_'+head]=r
        if not seed:
            compute('raw',xtrain,xquery)
            for key,M in [('pca',pca),('random',random)]:
                compute(key,(xtrain-xtrain.mean(0))@M,(xquery-xtrain.mean(0))@M)
            for k in ('ridge','rbf'):
                pos=list(raw['names']).index(k)
                np.testing.assert_array_equal(raw['y'][pos],preds['raw_'+k]['y'].astype('f'))
                np.testing.assert_array_equal(raw['p'][pos],preds['raw_'+k]['p'])
        else:
            state=read(packdir(name,j,'blind')/f'{seed}.npz')
            for mode in MODELS:
                f=restore(name,j,seed,mode)
                x=advance(f,a,TIMES[name],mode[0])
                y=advance(f,b,TIMES[name],mode[0])
                np.testing.assert_array_equal(x[0].numpy(),state[mode+'_train'])
                for key,p,v in zip(('z','u','v'),x,y):
                    np.testing.assert_array_equal(v.numpy(),state[mode+'_'+key])
                    compute(mode+'_'+key,p.numpy(),v.numpy())
        np.savez_compressed(folder/f'{seed}.npz',method=list(preds),
                            y=np.stack([a['y'] for a in preds.values()]).astype('f'),
                            p=np.stack([a['p'] for a in preds.values()]))


def errors(d,j,seed,pred):
    c=d['counts'].astype(float)
    f=c/np.where(c.sum(1)>0,c.sum(1),np.nan)[:,None]
    for key,y,p in zip(pred['method'],pred['y'],pred['p']):
        first,head=key.rsplit('_',1)
        np.testing.assert_allclose(p.sum(1),1.,atol=1.e-12,rtol=0.)
        assert (p>0).all()
        e=(y.astype(float)-d['y'])**2
        e[d['n']==0]=np.nan
        if first.endswith('_v'):
            e[:,0]=np.nan
        yield pd.DataFrame(dict(method=first,readout=head,fold=j,seed=seed,row=d['row'],
                         component=d['component'],mid=e[:,0,:128].mean(1),end=e[:,1,:128].mean(1),
                         other=e[:,1,128:].mean(1),ce=-(f*np.log(p)).sum(1)))


def projected(tr,d,j,t,seed,state,model,name,errors):
    _,ys,_=scaling(tr)
    s,b=ys[t,1,:128],ys[t,0,:128]
    target=tr['y'][tr['n'][:,t]>0,t,:128].astype(float)
    pca,random=baselines(tr)
    future=np.linalg.svd(target-target.mean(0),full_matrices=False)[2][:12].T
    idx=d['n'][:,t]>0
    y=d['y'][idx,t,:128].astype(float)
    y0=y-b
    f=restore(name,j,seed,model)
    h=f.rna[t]
    A=h.weight.detach().numpy()[:128]*s[:,None]
    offset=h.bias.detach().numpy()[:128]*s+b
    U,singular,_=np.linalg.svd(A,full_matrices=False)
    assert (singular>1.e-12*singular[0]).sum()==12
    z=state[model+('_v' if t else '_u')][idx].astype(float)
    q=z@A.T+offset
    old=state['y'][list(state['names']).index(model),idx,t,:128]
    assert np.max(abs(q-old))<2.e-6
    def mse(v):
        return (v*v).mean(1)
    def coverage(V):
        return mse(y0@V)*12/128/np.maximum(mse(y0),1.e-16)
    oracle=(y-offset)@U@U.T+offset
    floor=mse(oracle-y)
    left=mse(q-oracle)
    recentered=mse(y0-y0@U@U.T)
    error=mse(q-y)
    checks=[np.max(abs(error-left-floor)),np.max(abs((mse(y0)-recentered)-mse(y0)*coverage(U)))]
    # Invertible, non-orthogonal change of state coordinates.
    transform=np.eye(12)
    transform[0,1]=1.7
    rotated=A@np.linalg.inv(transform)
    V,_=np.linalg.qr(rotated)
    checks.extend([np.max(abs((z@transform.T)@rotated.T+offset-q)),
                   np.max(abs((y-offset)@V@V.T+offset-oracle))])
    assert max(checks)<1.e-10
    errors.extend(map(float,checks))
    return pd.DataFrame(dict(fold=j,method=model,seed=seed,row=d['row'][idx],time=('mid','end')[t],
        component=d['component'][idx],orig=error,constant=mse(y0),floor=floor,within=left,
        centered_floor=recentered,offset_penalty=floor-recentered,head=coverage(U),pca=coverage(pca),
        random=coverage(random),target_pca=coverage(future)))


def summarize(df,keys):
    meta=keys+['fold','row','component']
    values=[k for k in df if k not in meta+['seed']]
    rows=df.groupby(meta,as_index=False)[values].mean()
    out=[]
    for k,v in rows.groupby(keys):
        for lab in ['all']+sorted(v.fold.unique().tolist()):
            chosen=v if lab=='all' else v[v.fold==lab]
            support=(dict(n_mid=chosen.mid.count(),n_end=chosen.end.count()) if 'mid' in values
                     else dict(n=len(chosen)))
            out.append(dict(**dict(zip(keys,k)),fold=lab,**support,**chosen[values].mean().to_dict()))
    return out


def score(name):
    root=ROOT/name/'readout'
    records=json.loads((root/'seal.json').read_text())
    assert len(records)==FOLDS[name]*6 and all(sha(k)==v for k,v in records.items())
    tables=[]
    bounds=[]
    checks=[]
    for j in range(FOLDS[name]):
        tr,d=[packets(name,j,k) for k in ('train','score')]
        for seed in (0,*SEEDS):
            f=read(pack(name,j)/f'{seed}.npz')
            tables.extend(errors(d,j,seed,f))
            if seed:
                state=read(packdir(name,j,'blind')/f'{seed}.npz')
                for mode in MODELS:
                    for t in (0,1):
                        bounds.append(projected(tr,d,j,t,seed,state,mode,name,checks))
    save(summarize(pd.concat(tables),['method','readout']),name,'readout')
    save(summarize(pd.concat(bounds),['method','time']),name,'affine')
    write('evidence/'+name+'_readout_check.json',dict(maximum=max(checks),checks=len(checks),
          frozen_state_exact=True,raw_baselines_exact=True,sha256=sha(root/'seal.json')))


if __name__=='__main__':
    name=sys.argv[1]
    verify(name,'blind')
    for j in range(FOLDS[name]):
        fit(name,j)
        print(name,j,flush=True)
    root=ROOT/name/'readout'
    write(root/'seal.json',{str(f):sha(f) for f in sorted(root.glob('*/*.npz'))})
    score(name)
