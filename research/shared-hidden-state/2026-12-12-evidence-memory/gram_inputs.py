"""Paired waits and schedule changes. One row per well, times in days."""
from pathlib import Path

import numpy as np

ROOT=Path('incoming/assay_clocks')
SEEDS=(61,419,2053)
LINES=np.asarray(['A2780s','OVCAR3','OVCAR4','TOV112d'])


def load(name):
    with np.load(ROOT/(name+'.npz')) as data:
        return dict(data)


def subset(d,idx):
    return {k:v[idx] for k,v in d.items()}


def waiting(panel,channels=(0,),phase=True,restart=False):
    y=panel['y'][...,list(channels)]
    m,_,w,n,d=y.shape
    grid=np.indices((m,2,w)).reshape(3,-1)
    i,l,a=grid
    v=y.mean((1,2))
    t=np.diff(panel['clock'],axis=1).ravel()
    zero=np.zeros(m)
    if restart:
        v=y[:,1].mean(1)
        x=np.c_[v[:,3],4*(v[:,3]-v[:,2])]
        shift=t+2
    else:
        x=np.c_[v[:,1],2*(v[:,1]-v[:,0])]
        shift=zero
    if phase:
        x=np.c_[x,panel['phase']]
    if 'target' in panel:
        assert not restart
        idx=[6]
        tm=(panel['target']+6)[:,None]
    elif restart:
        idx=[5,6,7,8,9]
        tm=np.c_[6+t,zero+30,zero+54,zero+78,zero+102]
    else:
        idx=[4,2,3,5,6,7,8,9]
        tm=np.c_[zero+6,t-4,t+2,t+6,zero+30,zero+54,zero+78,zero+102]
    cut=(6+l*t[i]-shift[i])/24
    stamp=(tm[i]-shift[i,None])/24
    # The exposure can begin only after the common cut, irrespective of later choices.
    base=y[i,l,a,1]
    target=y[i,l,a][:,idx]-base[:,None]
    observed=y[i,l,a,3]-base if restart else np.zeros_like(base)
    data=dict(x=x[i],a=a,dose=panel['dose'][i,a],arm=l,set=i,t=stamp,
              y=target-observed[:,None],offset=observed,cut=cut,
              line=panel['line'][i],date=panel['date'][i],board=panel['plate'][i],
              context=np.empty((len(i),0)))
    return subset(data,l==1) if restart else data


def u2os():
    # The 2025 imaging paper reports nominal concentrations in micromolar.
    src=load('gutu')
    y=src['y']
    onset=src['onset']
    m=5
    x=np.empty((m,2,3,7,1))
    for k in range(m):
        t=onset[k]
        ids=np.asarray([t-18,t-6,t+5,t+11,t,t+15,69])-1
        for l in range(2):
            j=k+m*l
            x[k,l,0,:,0]=y[[0,2],1,j][:,ids].mean(0)
            x[k,l,1:, :,0]=y[[0,2],0,j][:,ids]
    table=dict(y=x,clock=np.c_[onset[:m],onset[m:]],target=69-onset[:m],
               line=np.repeat('U2OS',m),date=np.repeat('Gutu',m),plate=np.zeros(m,int),
               dose=np.tile([0,1.8,.0023],(m,1)))
    d=waiting(table,phase=False)
    # Each drug has its own solvent. Save both measured vehicle references for scoring only.
    c=np.empty((m,2,2))
    for k in range(m):
        for l in range(2):
            c[k,l]=y[[0,2],1,k+m*l,68]-y[[0,2],1,k+m*l,onset[k]-7]
    d['a'][d['a']==2]=3
    return d,c


def exposure(panel):
    is_eval='cut' in panel
    v=subset(panel,panel['ok']) if is_eval else panel
    t=v['t'][:,1:12 if is_eval else None]
    n=len(t)
    ref=v['y'][:,:1]
    x=ref.copy()
    if is_eval:
        cut=v['cut']
        duration=np.where(cut==100,200.,v['t'][np.arange(n),np.minimum(cut,7)])
        for s in np.unique(v['line']):
            for level in [50,100]:
                j=(v['line']==s)&(v['dose']==level)
                x[j]=ref[j].mean()
    else:
        duration=np.full(n,200.)
        cut=np.where(v['dose']>0,100,0)
    a=((v['dose']>0)&(cut!=0)).astype(int)
    context=(v['line'][:,None]==LINES).astype(float)
    assert (context.sum(1)==1).all()
    return dict(x=np.c_[x,context],context=context,a=a,dose=v['dose']*a,
                y=(v['y'][:,1:1+t.shape[1]]-ref)[:,:,None],t=t,cut=duration,
                offset=np.zeros_like(x),line=v['line'],arm=cut,level=v['dose'],rep=v['rep'])


def precheck():
    for ch in [(0,),(0,1),(1,)]:
        d=load('early')
        for measured in (True,False):
            u=waiting(d,ch,restart=measured)
            r={k:v.copy() for k,v in d.items()}
            j=4 if measured else 2
            r['y'][...,j:,:]=np.nan
            w=waiting(r,ch,restart=measured)
            for key in u.keys()-{'y'}:
                np.testing.assert_array_equal(u[key],w[key])
                if w[key].dtype.kind=='f':
                    assert np.isfinite(w[key]).all()
            assert (u['cut']>0).all() and np.all(np.diff(u['t'])>0)
            for i in np.unique(u['set']):
                assert len(np.unique(u['x'][u['set']==i],axis=0))==1
    m=load('withdraw')
    a=exposure(m)
    m['y'][:,1:]=np.nan
    b=exposure(m)
    for key in a.keys()-{'y'}:
        np.testing.assert_array_equal(a[key],b[key])
    assert np.isfinite(b['x']).all()
    assert len(np.unique(b['x'],axis=0))==4
    _,z=u2os()
    assert z.shape==(5,2,2)


if __name__=='__main__':
    precheck()
    print('forecast input independence ok')
