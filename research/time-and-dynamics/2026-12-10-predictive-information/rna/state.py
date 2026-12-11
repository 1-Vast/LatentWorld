"""Recover frozen latent-world population transition and out-of-culture first-stage predictions."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,'/root/autodl-tmp/lcw_route1_state12_20261210/reuse')
from reuse import load,windows,balance,mu,RATES
ROOT=Path('/root/autodl-tmp/lcw_route1_state12_20261210/reuse/out')
DATA='/root/autodl-tmp/lcw_stage1b_routes_20261210/large/temporal/edges.npz'
def state(a,refs,rates,c,path,level):
    i=path[:,0];k=path[:,level];t=a['source_time_hours'][i];tm=a['source_time_hours'][k]
    return mu(refs[c],tm)+np.exp(-(tm-t)[:,None]*rates)*(a['source'][i]-mu(refs[c],t))
def train(a,excluded=None):
    refs={};L=np.zeros((len(RATES),32))
    for c in sorted(set(a['background_id'])):
        tr=(a['background_id']==c)&(a['split']=='train')
        if excluded is not None:tr&=a['group_id']!=excluded
        from reuse import get_ref
        ref=get_ref(a,tr);refs[c]=ref
        t,h=a['source_time_hours'][tr],a['elapsed_hours'][tr]
        start=a['source'][tr]-mu(ref,t);end=a['target'][tr]-mu(ref,t+h)
        w=balance(a['group_id'][tr])
        for k,r in enumerate(RATES):L[k]+=w@((end-start*np.exp(-r*h[:,None]))**2).reshape(-1,32,5).mean(2)
    return refs,np.repeat(RATES[L.argmin(0)],5)
def build():
    w=np.load(ROOT/'weights.npz')
    with np.load(DATA) as d:
        shared=np.flatnonzero((d['source_observed'][d['split']=='train']&d['target_observed'][d['split']=='train']).all(0))
        b=np.sort(np.random.default_rng(1722).choice(np.setdiff1d(shared,np.r_[w['panel'],w['readout']]),32,replace=False))
    a=load(DATA,w['panel'],np.r_[w['readout'],b])
    refs,rates=train(a)
    np.testing.assert_array_equal(rates,w['rates'])
    for c in refs:
        np.testing.assert_array_equal(refs[c][0],w[c+'_time']);np.testing.assert_array_equal(refs[c][1],w[c+'_ref'])
    fixed={c:(w[c+'_time'],w[c+'_ref']) for c in refs}
    by={None:(fixed,w['rates'])};train_groups=np.unique(a['group_id'][a['split']=='train'])
    for group in train_groups:by[group]=train(a,group)
    p={'genes':w['panel'],'Agenes':w['readout'],'Bgenes':b}
    for k,(q,rr) in by.items():
        p[str(k)+'_rates']=rr
        for c,(tt,vals) in q.items():
            p[str(k)+'_'+c+'_times']=tt;p[str(k)+'_'+c+'_means']=vals
    for c in refs:
        for d in (2,3):
            allpaths=windows(a,d);paths=allpaths[a['background_id'][allpaths[:,0]]==c]
            if not len(paths):continue
            i,j=paths[:,0],paths[:,-1];role=a['split'][i];grp=a['group_id'][i]
            prefix=f'{c}_{d}_'; p[prefix+'paths']=paths;p[prefix+'target']=a['response'][j]
            for k in range(1,d):
                full=state(a,*by[None],c,paths,k);gen=full.copy();prior=np.empty_like(gen)
                for gg in (None,*np.unique(grp[role=='train'])):
                    rows=np.flatnonzero(role!='train') if gg is None else np.flatnonzero((role=='train')&(grp==gg))
                    ref,r=by[gg];gen[rows]=state(a,ref,r,c,paths[rows],k);prior[rows]=mu(ref[c],a['source_time_hours'][paths[rows,k]])
                p[prefix+str(k)+'_F']=gen;p[prefix+str(k)+'_ref']=prior;p[prefix+str(k)+'_full']=full
    np.savez_compressed('states.npz',**p)
if __name__=='__main__':build()
