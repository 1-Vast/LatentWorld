"""Matched continuous-time pulse constraints and shared-input direct drug-response baselines."""
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.optimize import lsq_linear
from scipy.spatial.distance import cdist

from data import arrays


def average(x,g):
    return np.mean([np.mean(x[g==v]) for v in np.unique(g)])


def score(d,i,end,mid):
    group=d['group'][i];a=d['a'][i]
    dr=end-mid-(d['y'][i]-d['m'][i])
    contrast=[]
    for j in np.unique(group):
        p=(group==j)&(a==1);q=(group==j)&(a==0)
        if p.any() and q.any():contrast.append((dr[p].mean()-dr[q].mean())**2)
    return average((end-d['y'][i])**2,group)+.5*np.mean(contrast)


def integral(t,k):
    return -np.expm1(-k*t)/k if k else t


def step(t,k,tau):
    w=np.maximum(t,0.)
    b=1./tau
    mixed=w*np.exp(-k*w) if abs(k-b)<1e-10 else (np.exp(-k*w)-np.exp(-b*w))/(b-k)
    return integral(w,k)-mixed


def standard(d,tr):
    return {line:(np.mean(d['o'][tr][d['line'][tr]==line]),np.mean(d['grow'][tr][d['line'][tr]==line]),max(.04,np.std(d['grow'][tr][d['line'][tr]==line]))) for line in sorted(set(d['line'][tr]))}


def geometry(d,i,t,settings,k,tau,mode='own',action=None):
    o=d['o'][i];raw=(t-d['t0'][i])/24
    refs=np.array([settings[s] for s in d['line'][i]])
    f=np.clip((d['grow'][i]-refs[:,1])/(2*refs[:,2]),-1,1)
    f1=f.copy()
    if mode=='skip':f1[:]=0
    if mode=='swap':
        for u in np.unique(d['group'][i]):
            kx=np.flatnonzero(d['group'][i]==u);kx=kx[np.argsort(d['well'][i][kx])]
            f1[kx]=np.roll(f[kx],1)
    a=d['a'][i] if action is None else np.repeat(action,len(i))
    first=step(t/24,k,tau)-step((t-24)/24,k,tau)
    second=a*(step((t-d['h'][i])/24,k,tau)-step((t-d['h'][i]-24)/24,k,tau))
    drift=integral(raw,k);offset=np.exp(-k*raw)*(o-refs[:,0])+refs[:,0]
    local=np.column_stack([drift,drift*f,-((1-f1)*first+(1-f)*second)/2,-((1+f1)*first+(1+f)*second)/2])
    design=np.column_stack([local*(d['line'][i]==line)[:,None] for line in settings])
    return design,offset


def prepare(d,tr,kind,cfg):
    setting=standard(d,tr);k,tau,alpha,rank=cfg
    stages=[d[f][tr] for f in ('tm','te')]
    w=np.array([1./np.sqrt(np.sum(d['group'][tr]==v)) for v in d['group'][tr]])
    w/=np.sqrt(np.mean(w*w))
    if kind in ('signed','free'):
        g=[geometry(d,tr,t,setting,k,tau) for t in stages]
        X=np.vstack([b[0] for b in g]);y=np.r_[d['m'][tr]-g[0][1],d['y'][tr]-g[1][1]]
        X=np.vstack([X*np.tile(w,2)[:,None],np.sqrt(alpha)*np.eye(X.shape[1])]);y=np.r_[y*np.tile(w,2),np.zeros(X.shape[1])]
        if kind=='signed':
            low=np.tile([-np.inf,-np.inf,0.,0.],len(setting))
            val=lsq_linear(X,y,bounds=(low,np.inf),tol=1e-12).x
        else:val=np.linalg.lstsq(X,y,rcond=None)[0]
        return setting,val
    A=np.vstack([direct(d,tr,t,setting) for t in stages]);y=np.r_[d['m'][tr]-d['o'][tr],d['y'][tr]-d['o'][tr]]
    mu=A.mean(0);scale=np.maximum(A.std(0),.08);A=(A-mu)/scale
    centers=A[np.random.default_rng(474).choice(len(A),min(rank,len(A)),replace=False)]
    A=expand(A,centers);ww=np.tile(w,2)
    ww=ww[:,None]*A
    val=solve(ww.T@ww+alpha*np.eye(ww.shape[1]),ww.T@(y*np.tile(w,2)),assume_a='pos')
    return setting,(val,mu,scale,centers)


def direct(d,i,t,setting,action=None):
    a=d['a'][i] if action is None else np.repeat(action,len(i))
    delta=(t-d['t0'][i])/24;h=d['h'][i]/24
    age=np.maximum(0.,t/24-h);applied=a*(age>0)
    local=[np.ones(len(i)),np.log1p(delta),delta,delta**2/50,np.log1p(h),age,applied,applied*age,applied*np.log1p(age),d['o'][i],d['grow'][i]]
    for k,tau in [(0.,.5),(.1,2.),(.1,8.)]:
        for s in (np.zeros(len(i)),h):
            b=step(t/24-s,k,tau)-step(t/24-s-1.,k,tau)
            if np.any(s):b*=a
            local.extend([b,b*d['grow'][i]])
    X=np.column_stack(local)
    return np.column_stack([X*(d['line'][i]==l)[:,None] for l in setting])


def expand(A,C):
    return np.column_stack([np.ones(len(A)),A,np.exp(-cdist(A,C,'sqeuclidean')/A.shape[1])])


def predict(d,i,t,kind,cfg,model,mode='own',action=None):
    k,tau,alpha,rank=cfg;s,v=model
    if kind in ('signed','free'):
        x,b=geometry(d,i,t,s,k,tau,mode,action);return b+x@v
    val,mu,scale,centers=v
    return d['o'][i]+expand((direct(d,i,t,s,action)-mu)/scale,centers)@val


def fit(folder,poison=False):
    out=Path(folder);out.mkdir(exist_ok=True);d=arrays(poison)
    tr,valid,alltr,te=[np.flatnonzero(x) for x in (d['split']=='fit',d['split']=='dev',d['split']!='external',d['split']=='external')]
    assert not set(d['batch'][alltr]) & set(d['batch'][te])
    pred={k:d[k][te] for k in ('line','plate','well','h','a','gap','t0','tm','te','group')}
    saved={};selection={}
    for mode in ('signed','free','direct'):
        grid=[(k,tau,lam,0) for k,tau,lam in itertools.product([0.,.1,.3],[.25,1.,4.,12.],[.1,4.])] if mode!='direct' else [(0.,1.,alpha,r) for alpha,r in itertools.product([.03,.1,1.,4.,16.,64.,256.,1024.],[0,32,128])]
        choices=[]
        for c in grid:
            m=prepare(d,tr,mode,c)
            v=[predict(d,valid,d[k][valid],mode,c,m) for k in ('te','tm')]
            choices.append(score(d,valid,*v))
        ix=int(np.argmin(choices));cfg=grid[ix];m=prepare(d,alltr,mode,cfg);saved[mode]=cfg,m;selection[mode]=[list(cfg),float(choices[ix]),len(grid)]
        for swap in (['own','skip','swap'] if mode!='direct' else ['own']):
            for k in ('te','tm'):
                pred[mode+'/'+swap+'/'+k]=predict(d,te,d[k][te],mode,cfg,m,swap)
        for action in (0,1):
            pred[mode+'/a'+str(action)]=predict(d,te,d['te'][te],mode,cfg,m,action=action)
    for mode in ('signed','free'):
        other='free' if mode=='signed' else 'signed'
        cfg=saved[other][0];m=prepare(d,alltr,mode,cfg);saved[mode+'-matched']=cfg,m
        for k in ('te','tm'):
            pred[mode+'-matched/own/'+k]=predict(d,te,d[k][te],mode,cfg,m)
    np.savez_compressed(out/'pred.npz',**pred)
    with (out/'weights.pkl').open('wb') as f:pickle.dump(saved,f)
    (out/'selection.json').write_text(json.dumps(selection,indent=2))
    print(selection,flush=True)


if __name__=='__main__':fit(sys.argv[1],len(sys.argv)>2)
