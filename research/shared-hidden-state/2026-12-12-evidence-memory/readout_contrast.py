"""Sensitivity of the fixed-head assay to resampling whole observed components."""
from pathlib import Path
import csv
import json
import sys

import numpy as np

from sources import sha


PAIRS=[('Ta_z','pca'),('Ta_z','random'),('Ta_z','raw'),('pca','raw'),('Ta_u','Ta_z'),
       ('Ta_v','Ta_u'),('Ta_v','Ta_z'),('T_v','T_z'),('D_v','D_z'),('Ta_v','Da_v'),
       ('Ta_v','Ta_native'),('Ta_v','mean'),('pca','mean')]


def fold(name,j):
    root=Path(f'studies/direction/{name}')
    scores=Path(f'studies/{name}_packets/grouped/{j}/score.npz')
    assert sha(scores)==json.loads(Path(f'evidence/{name}_packets.json').read_text())['file'][str(scores)]
    y=dict(np.load(scores))
    groups=y['component']
    values={}
    def add(k,pred):
        mse=((pred[:,:,:128].astype(float)-y['y'][:,:,:128])**2).mean(2)
        mse[y['n']==0]=np.nan
        values.setdefault(k,[]).append(mse)
    for seed in (0,61,419,2053,4099,8209):
        raw=dict(np.load(root/'readout'/str(j)/f'{seed}.npz'))
        for k,p in zip(raw['method'],raw['y']):
            if k.endswith('_rbf'):
                add(k[:-4],p)
        base=dict(np.load(root/'blind'/str(j)/(f'{seed}.npz' if seed else 'fixed.npz')))
        key='Ta' if seed else 'mean'
        add('Ta_native' if seed else 'mean',base['y'][list(base['names']).index(key)])
    return groups,{k:np.mean(v,0) for k,v in values.items()}


def report(name):
    root=Path(f'studies/direction/{name}')
    for p in (root/'readout'/'seal.json',root/'blind.json'):
        assert all(sha(k)==v for k,v in json.loads(p.read_text()).items())
    parts=[fold(name,j) for j in range(5 if name=='biddy' else 2)]
    groups=np.concatenate([g for g,_ in parts])
    folds=np.concatenate([np.full(len(g),j) for j,(g,_) in enumerate(parts)])
    full={k:np.concatenate([v[k] for _,v in parts]) for k in parts[0][1]}
    rows=[]
    for t in (0,1):
        ok=np.isfinite(full['mean'][:,t])
        comps,i=np.unique(groups[ok],return_inverse=True)
        n=len(comps)
        if name=='biddy':
            rng=np.random.default_rng(774)
            w=rng.multinomial(n,np.ones(n)/n,size=10000)
            boot=w/(w@np.bincount(i))[:,None]
        for a,b in PAIRS:
            if t==0 and (a.endswith('_v') or b.endswith('_v')):
                continue
            d=(full[a][:,t]-full[b][:,t])[ok]
            assert np.isfinite(d).all()
            ci=['',''] if name!='biddy' else np.quantile(boot@np.bincount(i,weights=d),[.025,.975])
            rows.append(dict(horizon=('mid','end')[t],a=a,b=b,origins=len(d),components=n,
                        a_minus_b=d.mean(),lo=ci[0],hi=ci[1],
                        **{'fold'+str(j):d[folds[ok]==j].mean() for j in range(len(parts))}))
    with Path(f'evidence/{name}_reader_change.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    report(sys.argv[1])
