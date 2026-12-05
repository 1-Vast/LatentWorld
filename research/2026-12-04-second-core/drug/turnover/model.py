"""Finite-population forecasting with fixed marginal growth, and nested dependence attribution."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import betaln,gammaln
from scipy.stats import poisson

LIMIT=45
METHODS=('poisson','no-turnover','moment-independent','moment-common','moment-dependent','observed-independent','observed-dependent','conditional-table')


def number(x):return int(hashlib.sha256(x.encode()).hexdigest()[:10],16)


def logchoose(n,k):
    return gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)


def offspring(m,q,rho):
    m=max(m,1e-6);q=np.clip(q,max(0.,1-m),1-1e-6);p=np.clip((1-q)/m,1e-8,1.)
    B=np.zeros((LIMIT+1,LIMIT+1));G=np.zeros_like(B);G[0,0]=1;B[0,0]=1
    for n in range(1,LIMIT+1):
        k=np.arange(n+1)
        if q<1e-12:B[n,n]=1
        elif rho<1e-6:B[n,k]=np.exp(logchoose(n,k)+k*np.log1p(-q)+(n-k)*np.log(q))
        else:
            scale=(1-rho)/rho;a=(1-q)*scale;b=q*scale
            B[n,k]=np.exp(logchoose(n,k)+betaln(k+a,n-k+b)-betaln(a,b))
        if p>=1-1e-12:G[n,n]=1
        else:
            last=np.arange(n,LIMIT+1);G[n,last]=np.exp(logchoose(last-1,n-1)+n*np.log(p)+(last-n)*np.log1p(-p))
            G[n,-1]+=max(0.,1-G[n].sum())
    P=B@G
    return P/P.sum(1,keepdims=True)


def transform(m,v):
    return np.clip(1.-2*m*m/max(v+m+m*m,1e-8),max(0.,1.-m),.995)


def fit(rows,s,e):
    groups=[np.asarray(r['pairs'][f'{s}-{e}'],int) for r in rows if f'{s}-{e}' in r['pairs'] and len(r['pairs'][f'{s}-{e}'])>0]
    n=np.array([len(g) for g in groups]);y=np.array([g.sum() for g in groups]);mu=(y.sum()+.25)/(n.sum()+.25)
    res=(y-n*mu)**2
    var=(res.sum()+mu)/(n.sum()+1)
    # E[(Y - nm)^2/n] = v + (n-1)c for equally distributed sibling outputs.
    X=np.column_stack([np.ones(len(n)),n-1]);penalty=8
    W=np.vstack([X,np.array([np.sqrt(penalty),0]),np.array([0,np.sqrt(penalty)])])
    v,c=lsq_linear(W,np.r_[res/n,np.sqrt(penalty)*var,0],bounds=(0,np.inf)).x
    q1=transform(mu,var);q2=transform(mu,v);rho=np.clip(c*(1-q2)/max(mu**2*q2,1e-10),0,.95)
    individual=np.concatenate(groups);qo=np.clip(((individual==0).sum()+q1*2.)/(len(individual)+2),max(0.,1-mu),.995)
    denominator=sum(len(v)*(len(v)-1) for v in groups)
    joint=sum((v==0).sum()*((v==0).sum()-1) for v in groups)
    ro=np.clip((joint-denominator*qo*qo)/max((denominator+12)*qo*(1-qo),1e-8),0,.95)
    ms=np.arange(LIMIT+1)
    pois=poisson.pmf(ms[None,:],(mu*ms)[:,None]);pois[:,-1]+=1-pois.sum(1)
    independent=offspring(mu,q1,0);tab=independent.copy()
    for nm in sorted(set(n)):
        h=np.bincount(np.minimum(y[n==nm],LIMIT),minlength=LIMIT+1)
        if nm<=LIMIT:tab[nm]=(h+4*independent[nm])/(len(y[n==nm])+4)
    return dict(zip(METHODS,[pois,offspring(mu,max(0.,1-mu),0.),independent,offspring(mu,q2,0.),offspring(mu,q2,rho),offspring(mu,qo,0.),offspring(mu,qo,ro),tab])),dict(mu=mu,variance=var,marginal_variance=v,covariance=c,moment_zero=q2,moment_rho=rho,observed_zero=qo,observed_rho=ro,n_training_families=len(n),n_training_ancestors=int(n.sum()))


def folds(rows,study):
    if study=='AU565':
        return [[r for r in rows if r['batch']==b] for b in sorted({r['batch'] for r in rows})]
    return [[r for r in rows if number(r['unit'])%4==k] for k in range(4)]


def evaluate(which):
    src=json.loads(Path('families.json').read_text());params={};pred=[];idx=[];weights={};keys=[];savedtruth=[]
    for st in ('AU565','HCT116'):
        r0=[r for r in src if r['study']==st]
        for fold,te in enumerate(folds(r0,st)):
            held={r['unit'] for r in te};tr=[r for r in r0 if r['unit'] not in held]
            for condition in sorted({r['condition'] for r in te}):
                train=[r for r in tr if r['condition']==condition]
                sample=[r for r in te if r['condition']==condition]
                if which=='poison':
                    # Preserve observable query size and censoring, remove every held offspring outcome.
                    sample=[{**r,'pairs':{g:[23]*len(v) for g,v in r['pairs'].items()},'counts':[33]*len(r['counts'])} for r in sample]
                kernels={}
                for s in range(6):
                    for e in range(s+1,min(s+3,7)):
                        if s==5:continue
                        P,a=fit(train,s,e);kernels[(s,e)]=P
                        p=f'{st}/{fold}/{condition}/{s}-{e}';params[p]=a
                        for name,val in P.items():weights[p+'/'+name]=val
                for s in (1,2,3):
                    e=s+2;g=f'{s}-{e}';pri=kernels[s,e]
                    composed={m:kernels[s,s+1][m]@kernels[s+1,e][m] for m in METHODS}
                    for r in sample:
                        if g not in r['pairs'] or not r['pairs'][g]:continue
                        y=r['counts'][e];n=len(r['pairs'][g]);assert n<LIMIT and y<LIMIT
                        for route,models in [('direct',pri),('two-step',composed)]:
                            for name,table in models.items():
                                key=[st,r['batch'],str(fold),condition,r['unit'],str(s*12),str(e*12),route,name]
                                idx.append(key);pred.append(table[n]);savedtruth.append([n,y if which!='poison' else 99]);keys.append(len(r['pairs'][g]))
    out=Path(which);out.mkdir(exist_ok=True);np.savez_compressed(out/'forecasts.npz',index=np.array(idx),prob=np.array(pred),input_count=keys);np.savez_compressed(out/'labels.npz',counts=savedtruth);np.savez_compressed(out/'weights.npz',**weights);(out/'params.json').write_text(json.dumps(params))


if __name__=='__main__':evaluate(sys.argv[1])
