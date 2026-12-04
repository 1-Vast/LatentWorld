"""Same input competing forecasters for the locked repair, compared per held-out clone."""
from pathlib import Path
import json
import numpy as np
from score import ridge, geomed, rmse, clone_interval, interaction_bootstrap

d=np.load('cells.npz')
out={}; matrices={};rows={}
for f in range(5):
    test=np.flatnonzero(d['fold']==f)
    has=(d['count'][test,3:5]>0).all(1)
    ids=test[has]
    train=np.flatnonzero((d['fold']!=f)&(d['count'][:,3:5]>0).all(1))
    g=d['target'][:,3]-d['target'][:,4]; truth=g[ids]
    common=g[train].mean(0)
    median=geomed(g[train]); rr=ridge(d['target'][train,0],g[train],d['target'][ids,0])
    for seed in (71,103):
        p=np.load(f'reliability/{f}-{seed}-reliable.npz')
        strong=np.load(f'artifacts/{f}-{seed}-direct-state.npz')['end'][has]
        q=p['end'][has,0]-p['end'][has,1]
        effect=q-truth
        candidates=dict(ridge=rr,common=common,geomed=median,direct_state=strong[:,0]-strong[:,1],
                        skip=p['skip_mean'][has,0]-p['skip_mean'][has,1])
        for key,alt in candidates.items():
            e=alt-truth
            rows[f,seed,key]=rmse(effect)-rmse(e)
            matrices[f,seed,key]=rmse(effect[:,None]-effect[None])-rmse(e[:,None]-e[None])
        sw=p['swap'][has][:,has]
        err=rmse(sw[:,:,0]-sw[:,:,1]-truth[:,None])
        np.fill_diagonal(err,np.nan);rows[f,seed,'swap']=rmse(effect)-np.nanmean(err,axis=1)
for name in ('ridge','common','geomed','direct_state','skip','swap'):
    difference=np.concatenate([np.mean([rows[f,seed,name] for seed in (71,103)],axis=0) for f in range(5)])
    out[name]={'branch':clone_interval(difference)}
    if name!='swap':
        pair={f:{'d':np.mean([matrices[f,seed,name] for seed in (71,103)],axis=0)} for f in range(5)}
        err=np.concatenate([M['d'].sum(1)/(len(M['d'])-1) for M in pair.values()])
        out[name]['interaction']={'delta':err.mean(),'ci95':interaction_bootstrap(pair,'d')}
Path('reliability-baselines.json').write_text(json.dumps(out,indent=2))
