"""Open-loop proper joint probabilities for two future recovered counts in start-eligible families."""
import hashlib
import itertools
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import gammaln,logsumexp,xlogy


def nb(y,m,k):
    m=np.maximum(m,1e-5); k=np.maximum(k,1e-4)
    return gammaln(y+k)-gammaln(k)-gammaln(y+1) + k*(-np.log1p(m/k))+xlogy(y,m/(m+k))


def blend(a,b,weight):
    if weight==0:return b
    if weight==1:return a
    return np.logaddexp(np.log(weight)+a,np.log1p(-weight)+b)


def likelihood(q,m1,m2,c,k1,k2,r,pi,mode):
    y1,y2=q.T
    m1=m1/(1-pi);m2=m2/(1-pi)
    a=nb(y1,m1,k1); b=nb(y2,m2,k2)
    if mode=='branch':
        # Immigration plus identically distributed, NB-offspring draws per observed unit.
        cnew=(y1+k1)/(m1+k1)
        b=nb(y2,m2*cnew,k2*(y1+k1)/(m1+k1))
    elif r:
        s=k1+y1
        post=nb(y2,m2*s/(k1+m1),s)
        b=blend(post,b,r)
    z=a+b
    if pi:
        zero=np.where((y1+y2)==0,0.,-np.inf)
        z=blend(zero,z,pi)
        a=blend(np.where(y1==0,0.,-np.inf),a,pi)
    return -z,-(z-a)


def keyfold(value):
    return hashlib.sha256(('recovery-20261204-'+value).encode()).digest()


class Study:
    def __init__(self,path):
        self.d=dict(np.load(path))
        self.n=self.d['c'];self.x=self.d['x'];self.c=self.d['cond'];self.u=self.d['unit'];self.day=self.d['days']
        self.b=self.d['block'];self.external=len(set(self.b))<len(self.b)/2
        groups=sorted(set(self.b),key=keyfold)
        self.f=np.array([groups.index(k) if self.external else groups.index(k)%5 for k in self.b])
        self.dn=cdist(np.log1p(self.n[:,0,None]),np.log1p(self.n[:,0,None]),'sqeuclidean')
        t=np.diff(self.day,axis=1)
        self.dc=self.dn/.35**2+(self.c[:,None]!=self.c[None,:])*2.5+cdist(t,t,'sqeuclidean')/9
        self.dx=cdist(self.x,self.x,'sqeuclidean')/max(1,self.x.shape[1])
        self.models=['shared size','branch','NB','ZI NB','joint direct','direct conditional','transport']
        self.config={}
        for name in self.models:
            widths=[0] if name in ['shared size','branch'] else [6,24,96]
            mix=[0,.5,1] if name in ['transport','joint direct'] else [1] if name=='shared size' else [0]
            pis=[0,.35,.65] if name in ['ZI NB','joint direct','direct conditional','transport'] else [0]
            gains=[0,.5,1,2] if name=='transport' else [1]
            self.config[name]=list(itertools.product(widths,[.3,1.,3.],mix,pis,gains))
        self.cache={}

    def rates(self,tr,te):
        ix=np.ix_(te,tr);w=np.exp(-.5*self.dc[ix]);ys=self.n[tr,1:]
        # Training-derived recovered count, conditional on available size, calendar and medium.
        base=(w@ys+2*ys.mean(0)+.1)/(w.sum(1)[:,None]+2.1)
        scale=np.maximum(.08,np.minimum(50,ys.mean(0)**2/np.maximum(1e-4,ys.var(0)-ys.mean(0))))
        dx=self.dx[ix];norm=np.median(self.dx[np.ix_(tr,tr)]);dist=self.dc[ix]+dx/max(norm,1e-8)*6
        means={0:base}
        for k in (6,24,96):
            nk=min(k,len(tr)); idx=np.argpartition(dist,nk-1,axis=1)[:,:nk]; sel=np.take_along_axis(dist,idx,axis=1)
            bw=np.maximum(.25,np.max(sel,axis=1,keepdims=True)-np.min(sel,axis=1,keepdims=True))
            a=np.exp(-(sel-sel.min(1,keepdims=True))/bw)
            means[k]=((a[:,:,None]*ys[idx]).sum(1)+3*base)/(a.sum(1)[:,None]+3)
        return base,means,scale

    def compute(self,tr,te):
        key=tuple(tr),tuple(te)
        if key not in self.cache:self.cache[key]=self.rates(tr,te)
        return self.cache[key]

    def params(self,data,name,config,te,swap=None,skip=False):
        k,f,r,pi,g=config;base,means,sh=data
        pred=means[k];m1=pred[:,0];m2=pred[:,1];delta=np.log(pred[:,0]/base[:,0])
        if name=='transport':
            d=0 if skip else delta if swap is None else delta[swap]
            m2=base[:,1]*np.exp(np.clip(g*d,-4,4))
        k1,k2=sh*f
        if name=='shared size':
            # Posterior shared gamma-frailty from one origin count and training-only stage means.
            k1=self.n[te,0]+k1
        mode='branch' if name in ('branch','direct conditional') else 'gamma'
        return m1,m2,k1,k2,r,pi,mode

    def score(self,tr,te,name,config,swap=None,skip=False):
        p=self.params(self.compute(tr,te),name,config,te,swap,skip)
        return likelihood(self.n[te,1:],p[0],p[1],self.n[te,0],*p[2:])

    def train(self,tr,name):
        v=np.zeros(len(self.config[name])); fs=self.f
        for i in np.unique(fs[tr]):
            a=tr[fs[tr]!=i];b=tr[fs[tr]==i]
            assert len(a) and len(b)
            for j,cfg in enumerate(self.config[name]):
                v[j]+=self.score(a,b,name,cfg)[0].mean()
        return self.config[name][v.argmin()]

    def run(self,out):
        n=len(self.n);rows=np.arange(n); allnames=self.models+['skip','swap'];scores={k:np.full((n,2),np.nan) for k in allnames}
        params={};choices=[]; covered=[]
        for f in np.unique(self.f):
            tr=rows[self.f!=f];te=rows[self.f==f];sel={name:self.train(tr,name) for name in self.models}
            choices.append(sel)
            for name,cfg in sel.items():
                scores[name][te]=np.stack(self.score(tr,te,name,cfg),1)
                m1,m2,k1,k2,r,pi,mode=self.params(self.compute(tr,te),name,cfg,te)
                arr=params.setdefault(name,np.zeros((n,7)))
                arr[te]=np.stack(np.broadcast_arrays(m1,m2,k1,k2,r,pi,int(mode=='branch')),1)
            cfg=sel['transport'];scores['skip'][te]=np.stack(self.score(tr,te,'transport',cfg,skip=True),1)
            # For each test family score every legal distinct first-step deviation separately.
            for source in np.unique(self.c[te]):
                sub=te[self.c[te]==source]
                if len(sub)<2:continue
                covered.extend(sub.tolist());total=np.zeros((len(sub),2))
                for s in range(1,len(sub)):
                    swap=np.roll(np.arange(len(sub)),s)
                    total+=np.stack(self.score(tr,sub,'transport',cfg,swap=swap),1)
                scores['swap'][sub]=total/(len(sub)-1)
        if self.external:units=self.b
        else:units=self.u
        def unitvals(a,mask):
            return np.array([a[(units==u)&mask].mean() for u in sorted(set(units[mask]))])
        def summary(a,mask):
            return [float(unitvals(a[:,j],mask).mean()) for j in (0,1)]
        result={k:summary(a,np.isfinite(a[:,0])) for k,a in scores.items()}
        common=np.isfinite(scores['swap'][:,0]);rng=np.random.default_rng(100372)
        compare={}
        for name in allnames:
            mask=common if name=='swap' else np.ones(n,bool)
            diff=unitvals(scores['transport'][:,0]-scores[name][:,0],mask)
            boot=rng.choice(diff,(4000,len(diff))).mean(1)
            compare[name]=dict(delta=float(diff.mean()),ci=np.quantile(boot,[.025,.975]).tolist(),wins=int((diff<0).sum()),
                               n=len(diff),per_experiment=diff.tolist() if self.external else None)
        outd=dict(families=n,external=self.external,units=len(set(units)),genes=self.x.shape[1],
            recovered=self.n.sum(0).tolist(),future_zeros=(self.n[:,1:]==0).sum(0).tolist(),both_zero=int((self.n[:,1:]==0).all(1).sum()),
            complete=int((self.n[:,1:]>0).all(1).sum()),matched_swap=len(covered),scores_joint_conditional=result,paired=compare,selected=choices)
        np.savez_compressed(out+'-pred.npz',truth=self.n,unit=self.u,block=self.b,fold=self.f,cond=self.c,
                            **{'scores_'+k:v for k,v in scores.items()},**{'parameters_'+k:v for k,v in params.items()})
        Path(out+'-scores.json').write_text(json.dumps(outd,indent=2));print(out,n,result,flush=True)


if __name__=='__main__':
    for name in sys.argv[1:]:
        Study(name+'.npz').run(name)
