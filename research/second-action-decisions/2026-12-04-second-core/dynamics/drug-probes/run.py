"""Fixed-budget state assimilation and training-only selection of a disjoint discovery panel."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

ARCH=Path('/root/autodl-tmp/lcw_menu50_20261203.uE2PHH')
SEQ=Path('/root/autodl-tmp/lcw_branch_native_functional_20261204a/CHLA9-input.npz')
LAM=(.12,1.,6.)
METHODS=('assimilated','ridge','svd','joint','kernel','analog')


def key(x): return hashlib.sha256(('drug-probes-20261204|'+str(x)).encode()).hexdigest()


def read(name):
    if name=='chla':
        z=np.load(SEQ); ok=np.isin(z['stage'],['ec2','vdc3']); ids=z['ids'][ok]; st=z['stage'][ok]
        # These calibrated producer arrays store utility (larger = stronger inhibition).
        y=z['rep'][ok]; ds=sorted(set(ids),key=key); folds=[]
        for j in range(len(ds)):
            held=[ds[j],ds[(j+1)%len(ds)]]; train=np.flatnonzero(~np.isin(ids,held));test=np.flatnonzero(np.isin(ids,held));folds.append((train,test))
        return dict(y=y.mean(2),rep=y,x=z['start'][ok],m=z['mid'][ok],ids=ids,stage=st,act=z['actions'],folds=folds)
    z=np.load(ARCH/(name+'.npz')); return dict(y=z['y'],rep=None,x=z['x'],m=None,ids=z['ids'],stage=np.repeat('all',len(z['ids'])),
                                               act=z['acts'],folds=[(z['tr'],z['te'])])


def centered(x):return x-x.mean(0)


def gram(x,tr,ix):
    a=x[tr].astype(float);scale=np.maximum(a.std(0),.05); ref=a.mean(0)
    zz=(x[ix]-ref)/scale; a=(a-ref)/scale
    return zz@a.T/max(a.shape[1],1)


def reference(y,stage,tr,ix):
    means={j:np.nanmean(y[tr[stage[tr]==j]],axis=0) for j in np.unique(stage[tr])}
    return np.stack([means.get(j,np.nanmean(y[tr],axis=0)) for j in stage[ix]])


def menu(d,tr):
    f=np.isfinite(d['y'][tr]).mean(0)
    rank=sorted(range(len(f)),key=lambda j:(-f[j],key(d['act'][j])))[:32]
    ordered=sorted(rank,key=lambda j:key('menu'+d['act'][j]));return np.array(ordered[:12]),np.array(ordered[12:])


def eligible(d,idx,p,q):
    return idx[np.isfinite(d['y'][idx][:,p]).all(1)&(np.isfinite(d['y'][idx][:,q]).sum(1)>=8)]


def sensors(p,y,groups):
    s=np.maximum(p.std(0),1e-8); a,b=np.triu_indices(len(p),1)
    ok=groups[a]==groups[b];a,b=a[ok],b[ok]
    best=np.nanargmax(y,axis=1)
    w=np.maximum(0,.5*((y[a,best[a]]-y[a,best[b]])+(y[b,best[b]]-y[b,best[a]])))
    w=np.nan_to_num(w); contrast=(p[a]-p[b])/s
    affinity=np.exp(-.5*contrast**2)
    def pick(value):
        chosen=[]; rem=value.astype(float).copy()
        for _ in range(4):
            benefit=rem@(1-affinity); benefit[chosen]=-np.inf
            j=int(np.argmax(benefit)); chosen.append(j); rem*=affinity[:,j]
        return chosen
    return {'cost':pick(w),'uniform':pick(np.ones(len(w))),'variance':np.argsort(-p.var(0))[:4].tolist(),
            **{f'random{i:02}':np.random.default_rng(56132+i).permutation(p.shape[1])[:4].tolist() for i in range(16)}},int((w>0).sum())


def masked_ridge(K,C,y,lam):
    result=np.zeros((len(C),y.shape[1]));res=np.zeros_like(y)
    for j,v in enumerate(y.T):
        seen=np.flatnonzero(np.isfinite(v)); k=K[np.ix_(seen,seen)];eye=np.eye(len(seen))
        inverse=solve(k+lam*eye,eye,assume_a='pos',check_finite=False)
        coef=inverse@v[seen];result[:,j]=C[:,seen]@coef
        res[seen,j]=coef/np.diag(inverse)
    res[~np.isfinite(y)]=np.nan
    return result,res


def make_base(d,tr,te,actions,mid_mode='correct'):
    yy=d['y'][:,actions];a=reference(yy,d['stage'],tr,tr); b=reference(yy,d['stage'],tr,te)
    K=gram(d['x'],tr,tr);C=gram(d['x'],tr,te); own=(K,C); mids=None
    if d['m'] is not None:
        ma=reference(d['m'],d['stage'],tr,tr);mb=reference(d['m'],d['stage'],tr,te)
        inv=solve(K+np.eye(len(tr)),np.eye(len(tr)),assume_a='pos');w=inv@(d['m'][tr]-ma)
        mid_train=ma+(K@w);mid_test=mb+C@w
        if mid_mode in ('skip','swap'):
            start=reference(d['x'],d['stage'],tr,te);common_update=mb+d['x'][te]-start
            delta=mid_test-common_update
            if mid_mode=='skip':mid_test=common_update
            else:mid_test=common_update+delta[np.maximum(swap_row(d['ids'][te],d['stage'][te]),0)]
        m=np.concatenate([mid_train,mid_test]);train=np.arange(len(tr));
        km=gram(m,train,train);cm=gram(m,train,len(tr)+np.arange(len(te)))
        K,C=(K+km)*.5,(C+cm)*.5; mids=(mid_train,mid_test)
    yp,err=masked_ridge(K,C,yy[tr]-a,1.)
    origin=masked_ridge(*own,yy[tr]-a,1.)[0]
    return dict(a=a,b=b,train=yy[tr]-a,prior=b+yp,origin=b+origin,res=err,K=K,C=C,mid=mids)


def readouts(B,ptr,pte,selected,m,lam):
    y=B['train'][:,12:];base=B['b'][:,12:];prior=B['prior'][:,12:];p=list(selected)
    x=ptr[:,p]-B['a'][:,p]; q=pte[:,p]-B['b'][:,p]
    if m=='assimilated':
        x=B['res'][:,p]; q=pte[:,p]-B['prior'][:,p]; y=B['res'][:,12:]; base=prior
    scale=np.maximum(np.sqrt(np.mean(x**2,0)),1e-7);x=x/scale;q=q/scale; gp=x@x.T/len(p); cp=q@x.T/len(p)
    if m in ('joint','kernel'):
        if m=='kernel':
            gp=np.exp(-cdist(x,x,'sqeuclidean')/(2*len(p)));cp=np.exp(-cdist(q,x,'sqeuclidean')/(2*len(p)))
        return base+masked_ridge((gp+B['K'])*.5,(cp+B['C'])*.5,y,lam)[0]
    if m=='svd':
        # Iterative truncated-SVD completion fit on training sources only.
        full=B['train'];filled=np.nan_to_num(full);mask=~np.isfinite(full)
        r=min({.12:2,1.:5,6.:10}[lam],len(filled)-1,full.shape[1]);r=max(1,r)
        for _ in range(8):
            _,_,basis=np.linalg.svd(filled,full_matrices=False);v=basis[:r];filled[mask]=((filled@v.T)@v)[mask]
        v=v.T; response=(pte[:,p]-B['b'][:,p])@v[p]@np.linalg.inv(v[p].T@v[p]+.12*np.eye(r));return base+response@v[12:].T
    if m=='analog':
        wt=np.exp(-cdist(q,x,'sqeuclidean')/(2*len(p)*lam));ok=np.isfinite(y);return base+(wt@np.nan_to_num(y))/np.maximum(wt@ok,1e-12)
    coef=np.zeros((len(p),y.shape[1])); eye=np.eye(len(p))
    for j,values in enumerate(y.T):
        ok=np.isfinite(values); xx=x[ok];coef[:,j]=solve(xx.T@xx+lam*len(xx)*eye,xx.T@values[ok],assume_a='pos')
    return base+q@coef


def loss(pred,y):
    real=np.where(np.isfinite(y),y,-np.inf);r=np.argsort(-np.where(np.isfinite(y),pred,-np.inf),axis=1,kind='stable');v=np.take_along_axis(real,r,axis=1)
    best=real.max(1);return np.stack([best-v[:,0],best-v[:,:3].max(1),v[:,0]>=best-1e-10,v[:,:3].max(1)>=best-1e-10,np.nanmean((pred-y)**2,axis=1)],axis=1)


def swap_row(ids,stage):
    ix=np.full(len(ids),-1,int)
    for level in np.unique(stage):
        rows=sorted(np.flatnonzero(stage==level),key=lambda i:key(ids[i]));n=len(rows)
        if n>1:
            assert len(set(ids[rows]))==n
            ix[rows]=np.roll(rows,-1)
    return ix


def split_inner(idx,ids):
    unique=sorted(set(ids[idx]),key=lambda u:key('inner'+str(u)));ng=max(1,len(unique)//4)
    val=np.isin(ids[idx],unique[:ng]);return idx[~val],idx[val]


def fit(name,out):
    d=read(name);out=Path(out);out.mkdir(exist_ok=True,parents=True); arrays={}; notes={}
    for fi,(tr,te) in enumerate(d['folds']):
        fit,dev=split_inner(tr,d['ids']); p,q=menu(d,fit);actions=np.r_[p,q]
        fit,dev,alltr,test=[eligible(d,i,p,q) for i in (fit,dev,tr,te)]
        assert not set(d['ids'][tr])&set(d['ids'][te]) and len(test)>0
        pfit=d['y'][fit][:,p];qfit=d['y'][fit][:,q];picks,pairs=sensors(pfit,qfit,d['stage'][fit]); Bv=make_base(d,fit,dev,actions); Bt=make_base(d,alltr,test,actions)
        vtarget=d['y'][dev][:,q]; remap=swap_row(d['ids'][test],d['stage'][test]); reps=1 if d['rep'] is None else d['rep'].shape[-1];prefix=str(fi)+'/'
        arrays.update({prefix+'test':test,prefix+'menu':q,prefix+'pool':p,prefix+'swap_index':remap,prefix+'ids':d['ids'][test],prefix+'common':Bt['b'][:,12:],prefix+'RNA':Bt['prior'][:,12:],prefix+'origin':Bt['origin'][:,12:]})
        if Bt['mid'] is not None:arrays[prefix+'predicted_mid']=Bt['mid'][1]
        log={'eligible_train':len(alltr),'eligible_test':len(test),'positive_opportunity_training_pairs':pairs,'picks':{k:d['act'][p[v]].tolist() for k,v in picks.items()},'settings':{}}
        alternate={mode:make_base(d,alltr,test,actions,mode) for mode in ('skip','swap')} if d['m'] is not None else {}
        for budget in (2,4):
            for policy,S in picks.items():
                selected=S[:budget];tag=f'{policy}-{budget}'; log['settings'][tag]={}
                for m in METHODS if policy=='cost' else ('assimilated',):
                    candidates=[readouts(Bv,pfit,d['y'][dev][:,p],selected,m,lam) for lam in LAM]
                    scores=[loss(v,vtarget).mean(0) for v in candidates]; j=min(range(len(LAM)),key=lambda j:(scores[j][0],scores[j][4]));lam=LAM[j];log['settings'][tag][m]=lam
                    for r in range(reps):
                        ptest=d['y'][test][:,p] if reps==1 else d['rep'][test][:,p,r]
                        namekey=prefix+tag+'-'+m+'-'+str(r);arrays[namekey]=readouts(Bt,d['y'][alltr][:,p],ptest,selected,m,lam)
                        if m=='assimilated' and policy=='cost':
                            swapped=readouts(Bt,d['y'][alltr][:,p],ptest[np.maximum(remap,0)],selected,m,lam);swapped[remap<0]=np.nan;arrays[namekey+'-swapped']=swapped
                            for mode,alt in alternate.items():
                                ablated=readouts(alt,d['y'][alltr][:,p],ptest,selected,m,lam)
                                if mode=='swap':ablated[remap<0]=np.nan
                                arrays[namekey+'-mid'+mode]=ablated
        notes[str(fi)]=log; print(name,fi,len(alltr),len(test),pairs,flush=True)
    np.savez_compressed(out/(name+'-forecast.npz'),**arrays);(out/(name+'-fit.json')).write_text(json.dumps(notes,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('out');a=p.parse_args();fit(a.name,a.out)
