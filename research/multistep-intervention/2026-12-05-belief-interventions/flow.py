"""Physical-time conditional quantile flow with a persistent rank-one population effect."""
import json
from collections import Counter
from pathlib import Path

import numpy as np


DATA = Path("/root/autodl-tmp/lcw_corpora_20261204/large/temporal/edges.npz")
R = np.linspace(0., 1., 33)
ALPHAS = (.1, 1., 10., 100.)


def weights(groups):
    n = Counter(groups)
    return np.array([1. / n[g] / len(n) for g in groups])


def fit(x, y, group, alpha):
    w = weights(group)
    xm, ym = w @ x, w @ y
    scale = np.sqrt(w @ (x - xm)**2).clip(.05)
    z = (x - xm) / scale
    coef = np.linalg.solve((z.T*w) @ z + np.eye(x.shape[1])*alpha/len(set(group)),
                           (z.T*w) @ (y - ym))
    return xm, scale, coef, ym


def predict(f, x):
    xm, s, coef, ym = f
    return (x-xm)/s @ coef + ym


def masses(x, cuts):
    return np.bincount(np.searchsorted(cuts, x), minlength=8)/len(x)


def cdf(q, cuts):
    # Right-continuous quantile convention also covers repeated empirical quantiles.
    return np.interp(cuts, q, R, left=0., right=1.)


def probabilities(q, cuts):
    return np.diff(np.r_[0., cdf(q, cuts), 1.]).clip(0.)


def load_data(data, cohort):
    z = data
    ids = np.unique(z['trajectory_id'][z['background_id']==cohort])
    paths = []
    for name in ids:
        ix = np.where(z['trajectory_id']==name)[0]
        ix = ix[np.argsort(z['step_index'][ix])]
        if len(ix)<2:
            continue
        i,j = ix[:2]
        assert z['target_id'][i] == z['source_id'][j]
        paths.append((i,j))
    tr = [i for i,j in paths if z['split'][i]=='train']
    panel = z['source_observed'][tr].all(0)
    def cloud(i, side):
        if not z[side+'_observed'][i,panel].all():
            raise ValueError('incompatible observed panel')
        return z[side+'_x'][i,z[side+'_valid'][i]][:,panel]
    x = np.stack([cloud(i,'source').mean(0) for i in tr])
    w = weights(z['group_id'][tr])
    center = w @ x
    _,_,vt = np.linalg.svd((x-center)*np.sqrt(w[:,None]),full_matrices=False)
    axis = vt[0] * np.sign(vt[0,np.argmax(abs(vt[0]))])
    def project(i,side):
        return (cloud(i,side)-center) @ axis
    # Endpoints are used to set the measurement scale only inside training.
    values = np.concatenate([project(k,side) for i,j in paths if i in tr
                             for k,side in [(i,'source'),(i,'target'),(j,'target')]])
    cuts = np.quantile(values,np.arange(1,8)/8)
    routes = []
    for i,j in paths:
        obs = [project(i,'source'),project(i,'target'),project(j,'target')]
        times = np.r_[z['source_time_hours'][i],z['source_time_hours'][j],
                      z['source_time_hours'][j]+z['elapsed_hours'][j]]
        assert np.allclose(np.diff(times),z['elapsed_hours'][[i,j]])
        routes.append(dict(name=z['trajectory_id'][i], group=z['group_id'][i],
                           split=z['split'][i],t=times,q=np.stack([np.quantile(a,R) for a in obs]),
                           y=np.stack([masses(a,cuts) for a in obs])))
    np.savez_compressed(cohort+'-axis.npz',center=center,axis=axis,panel=panel,cuts=cuts)
    return routes,cuts,int(panel.sum())


def features(q,t,h):
    return np.r_[q[::4],np.log1p(t/24),np.log1p(h/24)]


def velocities(rows, alpha):
    x,y,groups=[],[],[]
    for r in rows:
        for k,h in enumerate(np.diff(r['t'])):
            x.append(features(r['q'][k],r['t'][k],h))
            y.append((r['q'][k+1]-r['q'][k])/h)
            groups.append(r['group'])
    return fit(np.stack(x),np.stack(y),groups,alpha)


def roll(r, model, cuts):
    q=r['q'][0]
    marg=[]
    for k,h in enumerate(np.diff(r['t'])):
        q=np.sort(q+h*predict(model,features(q,r['t'][k],h)))
        marg.append(probabilities(q,cuts))
    return np.stack(marg)


def tilt(p):
    edges=np.r_[0.,p.cumsum()]
    return np.diff(edges*(1.-edges))


def modes(rows, alpha, cuts):
    # Use out-of-group drift predictions to estimate the residual components.
    modes=[]; labels=[]
    for g in sorted({r['group'] for r in rows}):
        model=velocities([r for r in rows if r['group']!=g],alpha)
        for r in rows:
            if r['group']!=g: continue
            ref=roll(r,model,cuts)
            v=np.stack([tilt(p) for p in ref])
            d=((r['y'][1:]-ref)*v).sum(1)/((v*v).sum(1)+.01)
            modes.append(d.clip(-1,1));labels.append(g)
    w=weights(labels)
    d=np.stack(modes)
    d-=w@d
    d/=(np.abs(d).max(axis=0)/.90).clip(1)
    return w,d


def joint(ref,w,d):
    cond=[.99*(p[None,:]+d[:,k,None]*tilt(p))+.01/len(p) for k,p in enumerate(ref)]
    table=(cond[0].T*w)@cond[1]
    assert np.all(table>0) and np.allclose(table.sum(1),.99*ref[0]+.01/8)
    assert np.allclose(table.sum(0),.99*ref[1]+.01/8)
    return table


def direct_x(r):
    return np.r_[r['q'][0,::4],r['t']/24]


def direct_fit(rows,alpha):
    # Each label is the empirical product from separate destructive samples of one trajectory.
    # Regress probabilities, then apply a common positive floor before conditioning.
    return fit(np.stack([direct_x(r) for r in rows]),
               np.stack([np.outer(*r['y'][1:]).ravel() for r in rows]),
               [r['group'] for r in rows],alpha)


def direct(r,model):
    j=predict(model,direct_x(r)).reshape(8,8).clip(0)
    return .99*j/j.sum()+.01/64


def score(table,row,other=None):
    a,b=row['y'][1:]
    s=table.sum(0); m=table.sum(1)
    obs=a if other is None else other
    fwd=-np.sum(np.outer(obs,b)*np.log(table/m[:,None]))
    back=-np.sum(np.outer(a,b)*np.log(table/s))
    return np.array([fwd,-b@np.log(s),back,-a@np.log(m),
                     -np.sum(np.outer(a,b)*np.log(table))])


def main():
    needed=('source_x','target_x','source_observed','target_observed','source_valid','target_valid',
            'trajectory_id','step_index','group_id','source_time_hours','elapsed_hours','background_id',
            'split','source_id','target_id')
    with np.load(DATA) as inp:
        z={k:inp[k] for k in needed}
    out={}
    fields=['future_given_mid','future_prior','mid_given_future','mid_prior','joint']
    for cohort in ['Cuomo','Jerber']:
        rows,cuts,n=load_data(z,cohort)
        train=[r for r in rows if r['split']=='train']
        schedules={tuple(r['t']) for r in train}
        sets={s:[r for r in rows if r['split']==s and tuple(r['t']) in schedules] for s in ('val','test')}
        def groupw(rs):return weights([r['group'] for r in rs])
        allpred={}; best={}; valby={}
        for alpha in ALPHAS:
            f=velocities(train,alpha); w,d=modes(train,alpha,cuts); dr=direct_fit(train,alpha)
            arrays={f'flow_{k}':v for k,v in enumerate(f)}
            arrays.update({f'direct_{k}':v for k,v in enumerate(dr)})
            np.savez_compressed(f'{cohort}-{alpha}-fit.npz',modes=d,weights=w,**arrays)
            for role,rs in sets.items():
                bank={'flow':[],'direct':[]}
                for r in rs:
                    bank['flow'].append(joint(roll(r,f,cuts),w,d))
                    bank['direct'].append(direct(r,dr))
                for typ,lst in bank.items(): allpred[role,typ,alpha]=np.stack(lst)
            for typ in ('flow','direct'):
                rr=sets['val']; js=allpred['val',typ,alpha]
                v=groupw(rr)@np.array([score(j,r)[0] for j,r in zip(js,rr)])
                valby[f'{typ}/{alpha}']=float(v)
                if typ not in best or v<best[typ][0]:best[typ]=v,alpha
        rs=sets['test']; group=groupw(rs); rec={}; tensors={}
        for typ in ['flow','direct']:
            js=allpred['test',typ,best[typ][1]]
            tensors[typ+'_joint']=js
            sc=np.stack([score(j,r) for j,r in zip(js,rs)])
            tensors[typ+'_scores']=sc
            rec[typ]=dict(zip(fields,(group@sc).tolist()))
            # All alternative test origins in same schedule and another independent group.
            swapped=[]; ww=[]
            for j,r in zip(js,rs):
                others=[x for x in rs if x['group']!=r['group'] and np.array_equal(x['t'],r['t'])]
                if others:
                    swapped.append(score(j,r,groupw(others)@np.stack([x['y'][1] for x in others]))[0])
                    ww.append(r)
            rec[typ]['swapped_mid']=float(groupw(ww)@swapped) if ww else None
            rec[typ]['groups']={g:np.mean(sc[[r['group']==g for r in rs]],0).tolist() for g in sorted({r['group'] for r in rs})}
        np.savez_compressed(cohort+'-pred.npz',groups=[r['group'] for r in rs],ids=[r['name'] for r in rs],
                            truth=[r['y'] for r in rs],hours=[r['t'] for r in rs],**tensors)
        out[cohort]=dict(training_paths=len(train),validation_paths=len(sets['val']),test_paths=len(rs),
                         training_groups=len({r['group'] for r in train}),test_groups=len(set(r['group'] for r in rs)),
                         shared_genes=n,alphas={k:v[1] for k,v in best.items()},validation=valby,metrics=rec)
    Path('flow-results.json').write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':main()
