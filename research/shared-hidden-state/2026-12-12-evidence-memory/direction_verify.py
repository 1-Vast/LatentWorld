"""Independent NumPy audit of grouped packets, archived states, heads and blind scores.

Run from EM12 with python direction_verify.py biddy (or iep). The archive
contains query states and training z0 only. This checks the readouts from
those states, without replaying optimization or the upstream encoder.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


SEEDS = (61, 419, 2053, 4099, 8209)
MODELS = ('D', 'T', 'Da', 'Ta', 'Drev', 'Trev')
METRICS = ('mid_mse', 'end_mse', 'ce', 'cos')
equal = np.testing.assert_array_equal


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def packets(name):
    root = Path(f'studies/{name}_packets/grouped')
    data = []
    for j in range({'biddy': 5, 'iep': 2}[name]):
        tr, q, s, g = [read(root/str(j)/(k+'.npz')) for k in ('train','query','score','genes')]
        assert set(q)=={'x'} and set(tr)=={'x','y','n','counts'}
        assert len(np.unique(g['genes']))==len(g['genes'])==256
        for x, a in ((tr['x'],tr), (q['x'],s)):
            assert x.shape==(len(a['n']),128) and a['y'].shape==(len(x),2,256)
            assert np.isfinite(x).all() and np.isfinite(a['y'][a['n']>0]).all()
            for key in ('n','counts'):
                assert (a[key]>=0).all() and np.equal(a[key],np.floor(a[key])).all()
            equal(a['counts'].sum(1),a['n'][:,1])
        assert len(s['row'])==len(q['x']) and np.all(np.diff(s['row'])>0)
        data.append((tr,q['x'],s,g['genes']))

    def all_rows(k):
        return np.concatenate([s[k] for _,_,s,_ in data])

    rows = all_rows('row')
    order = np.argsort(rows)
    ids = all_rows('id')[order]
    equal(rows[order],np.arange(len(rows)))
    assert len(np.unique(ids))==len(rows)
    equal(ids,np.random.default_rng(81404).permutation(np.sort(ids)))
    n = all_rows('n')[order]
    equal(all_rows('largest')[order],n[:,1]==n[:,1].max())
    if name=='biddy':
        equal([len(n),*(n>0).sum(0),sum(n[:,1]>=2)],[264,202,55,32])
    else:
        equal(all_rows('component'),all_rows('id'))
        equal(data[0][2]['id']<len(data[0][1]),np.ones(len(data[0][1]),bool))
        equal([sum(s['n'][:,1]>=2) for _,_,s,_ in data],[157,105])

    # Training packets omit identities. Verify the sorted complement by all
    # counts plus every common molecular coordinate, including the origins.
    overlap = []
    for tr, _, s, g in data:
        train_rows = np.setdiff1d(rows,s['row'])
        for k in ('n','counts'):
            equal(tr[k],all_rows(k)[order][train_rows])
        for _, x, other, og in data:
            if s is other:
                continue
            assert not np.intersect1d(s['component'],other['component']).size
            ix = np.searchsorted(train_rows,other['row'])
            equal(train_rows[ix],other['row'])
            for width in (128,256):
                genes, a, b = np.intersect1d(g[:width],og[:width],return_indices=True)
                assert len(genes)>0
                if width==128:
                    equal(tr['x'][ix][:,a],x[:,b])
                    overlap.append(len(genes))
                else:
                    equal(tr['y'][ix][:,:,a],other['y'][:,:,b])
    return data,min(overlap)


def predictions(file, size):
    a = read(file)
    keys = a.pop('names').tolist()
    y, p = a.pop('y'), a.pop('p')
    assert len(keys)==len(set(keys)) and y.shape==(len(keys),size,2,256)
    assert p.shape==(len(keys),size,3) and (p>0).all() and np.isfinite(y).all()
    np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-12,rtol=0.)
    return dict(zip(keys,zip(y,p))),a


def losses(x,s,pair):
    y,p = pair
    out = np.full((len(x),4),np.nan)
    mid, end = (s['n']>0).T
    for j, keep in enumerate((mid,end)):
        residual = y[keep,j,:128].astype(float)-s['y'][keep,j,:128]
        out[keep,j] = np.mean(residual**2,axis=1)
    out[end,2] = -np.sum(s['counts'][end]*np.log(p[end]),axis=1)/s['n'][end,1]
    start = x[end].astype(float)
    a,b = y[end,1,:128]-start, s['y'][end,1,:128]-start
    den = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    out[end,3] = np.divide((a*b).sum(1),den,out=np.zeros_like(den),where=den>0)
    return out


def summarize(scores,n,component):
    mid,end = (n>0).T
    counts = dict(origins=len(n),mid=int(mid.sum()),end=int(end.sum()),pair=int(sum(n[:,1]>=2)),
                  triple=int(sum(mid & end)),components=len(np.unique(component)))
    result = {k:dict(zip(METRICS,np.nanmean(v,axis=0).tolist())) for k,v in scores.items()}
    return dict(counts=counts,scores=result)


def verify(name):
    root = Path('studies/direction')/name
    data, shared = packets(name)
    errors, folds, pooled = {}, {}, []

    def close(key,actual,expected,tol=4.e-6):
        np.testing.assert_allclose(actual,expected,rtol=tol,atol=tol,err_msg=key)
        errors[key] = max(errors.get(key,0.),float(np.max(abs(actual-expected))))

    for j,(tr,x,s,_) in enumerate(data):
        folder = root/'blind'/str(j)
        fixed, meta = predictions(folder/'fixed.npz',len(x))
        train = [tr['y'][tr['n'][:,t]>0,t].astype(float) for t in range(2)]
        mu = np.stack([v.mean(0) for v in train])
        sd = np.maximum(.1,np.stack([v.std(0) for v in train]))
        c = tr['counts'][tr['n'][:,1]>0].astype(float)
        freq = c/c.sum(1,keepdims=True)
        prior = (freq.mean(0)+1.e-4/3)/1.0001
        mean_y, mean_p = fixed['mean']
        equal(mean_y,np.broadcast_to(mu.astype('f'),mean_y.shape))
        common = (freq.sum(0)+.5)/(len(c)+1.5)
        close('mean_p',mean_p,np.broadcast_to(common,mean_p.shape),1.e-12)
        for t in range(2):
            shift = mu[t,:128]-tr['x'][tr['n'][:,t]>0].astype(float).mean(0)
            close('drift',fixed['drift'][0][:,t,:128],x+shift)
        equal(np.sort(meta['other']),np.arange(len(x)))
        assert (meta['other']!=np.arange(len(x))).all()
        assert (meta['nearest']!=np.arange(len(x))).all()
        values = {k:[] for k in MODELS}
        changes = {}
        for seed in SEEDS:
            out, a = predictions(folder/f'{seed}.npz',len(x))
            for m in MODELS:
                values[m].append(losses(x,s,out[m]))
            for m in ('D','T','Da','Ta'):
                w = read(root/'weights'/str(j)/str(seed)/(m+'.npz'))
                u,v = a[m+'_u'].astype(float),a[m+'_v'].astype(float)
                assert u.shape==v.shape==a[m+'_z'].shape==(len(x),12)
                assert a[m+'_train'].shape==(len(tr['x']),12)

                def rna(t,h):
                    key = f'rna.{t}.'
                    return (h@w[key+'weight'].T+w[key+'bias'])*sd[t]+mu[t]

                W = w['readout.weight'].astype(float)

                def prob(h):
                    logits = h@W.T+w['readout.bias']
                    e = np.exp(logits-logits.max(1,keepdims=True))
                    return .75*e/e.sum(1,keepdims=True)+.25*prior

                y,p = out[m]
                close('mid',y[:,0],rna(0,u))
                close('end',y[:,1],rna(1,v))
                close('p',p,prob(v))
                if m[0]=='D':
                    continue
                new = a[m+'_new']
                # Log-odds contrasts span the observed two-dimensional row
                # space. Every new vector must have the same orthogonal part.
                contrast = W[1:]-W[0]
                assert np.linalg.matrix_rank(contrast)==2
                Q = np.linalg.qr(contrast.T)[0]
                close('log_odds',(new-v)@contrast.T,0.,1.e-10)
                centered = new-new.mean(0)
                close('common_null',centered-(centered@Q)@Q.T,0.,1.e-10)
                close('null_p',prob(new),prob(v),1.e-11)
                equal(out[m+'_null'][1],p)
                close('null_y',out[m+'_null'][0][:,1],rna(1,new))
                variants = ['clear','mean','random','null']+['near'+str(k) for k in range(len(meta['nearest']))]
                for suffix in variants:
                    key = m+'_'+suffix
                    alt,q = out[key]
                    equal(alt[:,0],y[:,0])
                    changes.setdefault(key,[]).append([
                        np.mean((alt[:,1,:128].astype(float)-y[:,1,:128])**2),np.mean((q-p)**2)])
            for tag in ('','a'):
                for field,label in enumerate(('y','p')):
                    expected = (out['T'+tag][field].astype(float)+out['D'+tag][field])*.5
                    close('half_'+label,out['F'+tag][field],expected,5.e-7 if field==0 else 1.e-13)

        scores = {m:np.mean(v,axis=0) for m,v in values.items()}
        scores['mean'] = losses(x,s,fixed['mean'])
        pooled.append(scores)
        folds[str(j)] = summarize(scores,s['n'],s['component'])
        folds[str(j)]['change_rms_y_p'] = {k:np.sqrt(np.mean(v,axis=0)).tolist() for k,v in changes.items()}

    pooled = {m:np.vstack([d[m] for d in pooled]) for m in pooled[0]}
    rows = [np.concatenate([s[k] for _,_,s,_ in data]) for k in ('n','component')]
    return dict(name=name,seeds=SEEDS,folds=folds,overall=summarize(pooled,*rows),
                max_abs=errors,min_shared_origin_genes=shared,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=='__main__':
    name, = sys.argv[1:]
    result = verify(name)
    Path(f'evidence/{name}_independent.json').write_text(
        json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
