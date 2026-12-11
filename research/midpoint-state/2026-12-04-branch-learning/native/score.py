"""Read saved test predictions and frozen real clone outcomes; evaluate branch and interaction separately."""
import hashlib
import json
from pathlib import Path
import itertools

import numpy as np

METHODS=('state','branch','interaction','both','direct-state','direct-both')
SEEDS=(71,103)


def rmse(x):
    return np.sqrt(np.mean(np.square(x),axis=-1))


def geomed(y):
    x=y.mean(0)
    for _ in range(250):
        w=1/np.maximum(1.e-7,np.linalg.norm(y-x,axis=1))
        new=np.average(y,axis=0,weights=w)
        if np.max(abs(new-x)) < 1.e-7: break
        x=new
    return x


def ridge(x,y,q):
    # Unpenalized intercept, inner PRESS computed on training rows only.
    center=x.mean(0)
    scale=np.maximum(x.std(0),.1)
    X=(x-center)/scale
    U,s,Vh=np.linalg.svd(X,full_matrices=False)
    v=y.mean(0); T=U.T@(y-v)
    best=None
    for alpha in (.01,.1,1.,10.,100.,1000.,10000.):
        hat=s*s/(s*s+alpha)
        fit=U@(hat[:,None]*T)+v
        loo=(y-fit)/np.maximum(1.e-9,(1.-1/len(x)-(U*U)@hat))[:,None]
        score=rmse(loo).mean()
        if best is None or score < best[0]: best=(score,alpha)
    alpha=best[1]
    return ((q-center)/scale)@Vh.T@((s/(s*s+alpha))[:,None]*T)+v


def clone_interval(d):
    d=np.asarray(d); rng=np.random.default_rng(719)
    idx=rng.integers(len(d),size=(8000,len(d)))
    return {'delta':float(d.mean()),'ci95':np.quantile(d[idx].mean(1),[.025,.975]).tolist(),
            'wins':int((d<0).sum()),'n':len(d)}


def interaction_bootstrap(per_fold, metric):
    # Resample clone IDs independently within original test folds. Recompute pair metrics
    # among distinct original clones with multiplicities, then weight folds by clone count.
    rng=np.random.default_rng(509); sums=np.zeros(6000); denoms=np.zeros(6000)
    for fold,o in per_fold.items():
        delta=o[metric]
        n=len(delta)
        draws=rng.multinomial(n,np.ones(n)/n,size=len(sums))
        weights=draws[:,:,None]*draws[:,None,:]
        weights[:,np.arange(n),np.arange(n)]=0
        d=weights.sum((1,2))
        valid=d>0
        sums[valid]+=n*(weights[valid]*delta).sum((1,2))/d[valid]
        denoms[valid]+=n
    return np.quantile(sums/denoms,[.025,.975]).tolist()


def summarize():
    d=np.load('cells.npz')
    folder=Path('artifacts')
    outputs={}; rows={}; metrics={}; matrices={}; arrays=0
    for seed in SEEDS:
        rows[seed]={}; matrices[seed]={}
        for fold in range(5):
            f=np.load(folder/f'{fold}-{seed}-state.npz')
            test=f['idx']; n=len(test); count=d['count'][test]
            train=np.flatnonzero(d['fold']!=fold)
            f_end=np.flatnonzero((count[:,3:5]>0).all(1)); f_mid=np.flatnonzero((count[:,1:3]>0).all(1))
            complete=np.flatnonzero((count>0).all(1)); dataset_h={}
            methods={}; results={}
            for name in METHODS:
                a=np.load(folder/f'{fold}-{seed}-{name}.npz')
                assert np.array_equal(a['idx'],test)
                np.testing.assert_array_equal(a['truth'],d['target'][test])
                methods[name]=dict(end=a['end'],mid=a['mid'])
                arrays+=len(a.files)
                if name=='both':
                    for route in ['skip_mean','skip_all']:
                        methods[route]=dict(end=a[route])
                    # Keep substitutions as outcomes before scoring, so self swap is directly verifiable.
                    np.testing.assert_allclose(a['swap'][np.arange(n),np.arange(n)],a['end'],atol=1.e-5)
                    wrong=a['swap'][f_end][:,f_end]
                    contrast=wrong[:,:,0]-wrong[:,:,1]
                    truth=d['target'][test[f_end],3]-d['target'][test[f_end],4]
                    swerr=rmse(contrast-truth[:,None]); np.fill_diagonal(swerr,np.nan)
                    results['swap_mean_increment/branch']=np.nanmean(swerr,axis=1)
                    rest=a['restart']
                    rt=d['target'][test[complete],3]-d['target'][test[complete],4]
                    rv=rest[:,0]-rest[:,1]
                    results['restart/complete_branch']=rmse(rv-rt)
                    rer=rmse(rv[None]-rt[:,None]);np.fill_diagonal(rer,np.nan)
                    results['swap_restart/complete_branch']=np.nanmean(rer,axis=1)
                    results['both/complete_branch']=rmse(a['end'][complete,0]-a['end'][complete,1]-rt)
                    cm=[np.where(f_end==r)[0][0] for r in complete]
                    results['swap_mean_increment/complete_branch']=results['swap_mean_increment/branch'][cm]
            for horizon,available,stage in [('end',f_end,3),('mid',f_mid,1)]:
                eligible=train[(d['count'][train,stage:stage+2]>0).all(1)]
                y=d['target'][eligible,stage:stage+2]
                tr=y[:,0]-y[:,1]; xt=d['target'][eligible,0]
                qs=d['target'][test[available],0]
                direct=ridge(xt,tr,qs)
                allpred={k:v[horizon][available,0]-v[horizon][available,1] for k,v in methods.items() if horizon in v}
                allpred.update(ridge=direct,common=np.repeat(tr.mean(0)[None],len(available),0),
                               geomed=np.repeat(geomed(tr)[None],len(available),0),zero=np.zeros_like(direct))
                ytest=d['target'][test[available],stage:stage+2]
                truth=ytest[:,0]-ytest[:,1]
                prefix='' if horizon=='end' else 'mid_'
                for name,p in allpred.items():
                    err=p-truth
                    results[name+'/'+prefix+'branch']=rmse(err)
                    diff=rmse(err[:,None]-err[None])
                    if horizon=='end':
                        matrices[seed].setdefault(fold,{})[name]=diff
                    results[name+'/'+prefix+'interaction']=diff.sum(1)/(len(diff)-1)
                    if name in methods:
                        results[name+'/'+prefix+'endpoint']=rmse(methods[name][horizon][available]-ytest).mean(1)
            rows[seed][fold]=results
        names=rows[seed][0].keys()
        for k in names:
            metrics.setdefault(k,{})[str(seed)]=float(np.concatenate([rows[seed][f][k] for f in range(5)]).mean())
    comparisons={}
    for k,v in [('both','state'),('branch','state'),('interaction','state'),('both','branch'),
                ('both','interaction'),('both','direct-both'),('both','ridge'),('both','geomed'),
                ('both','common'),('both','skip_mean'),('both','skip_all'),('both','swap_mean_increment')]:
        comp={}
        for m in ['branch','interaction']:
            if f'{v}/{m}' not in rows[71][0]:continue
            per_fold={f:np.mean([rows[s][f][f'{k}/{m}']-rows[s][f][f'{v}/{m}'] for s in SEEDS],axis=0)
                      for f in range(5)}
            values=np.concatenate(list(per_fold.values()))
            obj=clone_interval(values)
            obj['fold_deltas']=[float(val.mean()) for val in per_fold.values()]
            if m=='interaction':
                tables={f:{'difference':np.mean([matrices[s][f][k]-matrices[s][f][v] for s in SEEDS],0)} for f in range(5)}
                obj['ci95']=interaction_bootstrap(tables,'difference')
            comp[m]=obj
        comparisons[k+' - '+v]=comp
    summary=dict(protocol_sha=Path('protocol.sha256').read_text().split()[0],
                 dataset_sha=hashlib.sha256(Path('cells.npz').read_bytes()).hexdigest(),
                 n_clones=143,n_mid=114,n_end=44,n_complete=15,n_cells=len(d['values']),
                 n_source_cells=int((d['stage']==0).sum()),median_source_cells=float(np.median(d['count'][:,0])),
                 n_checkpoints=len(list(folder.glob('*.pt'))),n_outputs=len(list(folder.glob('*.npz'))),
                 n_arrays=arrays,scores=metrics,comparisons=comparisons,
                 scored_seed_mean={k:float(np.mean(list(v.values()))) for k,v in metrics.items()})
    Path('scores.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('evaluated',arrays,'stored arrays from',summary['n_outputs'],'fold/seed/methods')
    print(json.dumps({k:summary['scored_seed_mean'][k] for k in ['state/branch','state/interaction','both/branch','both/interaction','ridge/branch','common/branch','skip_mean/branch','swap_mean_increment/branch','restart/complete_branch','both/complete_branch']},indent=1))


if __name__=='__main__':
    summarize()
