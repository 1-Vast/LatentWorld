"""Fixed mean with an observed count layer; out-of-fold residual fusion for sister-cell ATAC."""
import csv,hashlib,pickle,sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import betabinom,binom
from panels import ORIGIN,inside
from design import raw_ridge,simplex,write
from experiment import OUT
sys.path.insert(0,str(ORIGIN))
from belief import Belief

def folds(ids):
    order=sorted(range(len(ids)),key=lambda i:hashlib.sha256(('s2m50'+str(ids[i])).encode()).digest())
    idx=np.zeros(len(ids),int);idx[order]=np.arange(len(ids))%5;return idx

def predict(z,tr,te):
    x=z['x'];y=z['y'];m=Belief({'rna':x[tr]},y[tr])
    return m.direct({'rna':x[te]},1.,True)

def oof(z,idx):
    ff=folds(z['group'][idx]);p=np.zeros_like(z['y'][idx])
    for k in np.unique(ff):p[ff==k]=predict(z,idx[ff!=k],idx[ff==k])
    return p

def ll(c,p,k=None):
    n=c.sum(1)
    ans=gammaln(n+1)-gammaln(c+1).sum(1)
    if k is None:return ans+(c*np.log(p)).sum(1)
    a=p*k[:,None]
    return ans+gammaln(k)-gammaln(k+n)+(gammaln(c+a)-gammaln(a)).sum(1)

def features(p,n):
    return np.column_stack([-(p*np.log(p)).sum(1),np.log1p(n)])
def report_count(z,tr,te):
    c=z['rep'].sum(1);n=c.sum(1)
    def smooth(p):return (p+.0001)/(1+.0001*p.shape[1])
    ptr=smooth(oof(z,tr));p=smooth(predict(z,tr,te))
    x=features(ptr,z['rna_n'][tr]);mu=x.mean(0);sd=np.maximum(x.std(0),.1)
    t=(x-mu)/sd;q=(features(p,z['rna_n'][te])-mu)/sd
    result={};out=dict(counts=c[te],mean=p,ids=z['group'][te]);weights={}
    for m in ('multinomial','global','source'):
        k=None;params=None
        if m!='multinomial':
            cols=0 if m=='global' else 2
            def concentration(theta,design):return np.exp(np.clip(theta[0]+design[:,:cols]@theta[1:],-4,9))
            def obj(theta):return -ll(c[tr],ptr,concentration(theta,t)).mean()+.01*np.dot(theta[1:],theta[1:])
            opt=minimize(obj,np.zeros(cols+1),method='L-BFGS-B',bounds=[(-4,9)]+[(-3,3)]*cols)
            if not opt.success:raise ValueError(opt.message)
            params=opt.x.tolist();k=concentration(opt.x,q)
            weights[m]=dict(theta=opt.x,mu=mu,sd=sd)
            out[m+'_k']=k
        loss=-ll(c[te],p,k);nn=n[te,None]
        if k is None:dist=binom(nn,p)
        else:dist=betabinom(nn,k[:,None]*p,k[:,None]*(1-p))
        lo=dist.ppf(.05);hi=dist.ppf(.95);cover=(lo<=c[te])&(c[te]<=hi)
        out[m+'_nll']=loss;out[m+'_lo']=lo;out[m+'_hi']=hi
        def scores(mask):
            return dict(n=int(mask.sum()),nll=float(loss[mask].mean()),coverage=float(cover[mask].mean()),
                        width_fraction=float(((hi-lo)/nn)[mask].mean()))
        result[m]=dict(all=scores(np.ones(len(loss),bool)),by_depth={name:scores(mask) for name,mask in
            [('one',n[te]==1),('2to4',(n[te]>1)&(n[te]<5)),('5plus',n[te]>=5)] if mask.any()},params=params,
            concentration=None if k is None else np.quantile(k,[.1,.5,.9]).tolist())
    for a,b in [('multinomial','global'),('global','source')]:
        delta=out[a+'_nll']-out[b+'_nll']
        boot=np.random.default_rng(457).choice(delta,(3500,len(delta))).mean(1)
        result[a+'_to_'+b]=dict(mean=float(delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist())
    with (OUT/'count_weights.pkl').open('wb') as f:pickle.dump(weights,f)
    np.savez_compressed(OUT/'count.npz',**out)
    return result

def fusion(z):
    from sensitivity import aggregate,h5counts,lsi
    idx=np.flatnonzero(z['atac_n']>0);ids=z['group'][idx]
    with inside(ORIGIN):
        with open('raw/clone_map.csv') as f:r=[v for v in csv.DictReader(f) if v['assay']=='atac' and v['day']=='d2']
        bc,counts=h5counts('atac');data=aggregate(r,ids,bc,counts)
    tr=np.flatnonzero(z['split'][idx]=='train');te=np.flatnonzero(z['split'][idx]=='test')
    def views(fit,test):
        # RNA residuals themselves are out-of-fold predictions inside this training fold.
        residual=z['y'][idx[fit]]-oof(z,idx[fit])
        first=predict(z,idx[fit],idx[test]);a=lsi(data,fit)
        rr=raw_ridge(a[fit],residual,a[test])-residual.mean(0)
        return first,rr
    ff=folds(ids[tr]);inner=np.zeros_like(z['y'][idx[tr]]);corr=inner.copy()
    for k in np.unique(ff):
        val=ff==k;inner[val],corr[val]=views(tr[~val],tr[val])
    y=z['y'][idx[tr]]; vals=[]
    for alpha in [0,.125,.25,.5,1.]:
        diff=((y-inner)**2-(y-simplex(inner+alpha*corr))**2).mean(1)
        vals.append((alpha,float(diff.mean()),float(diff.std(ddof=1)/np.sqrt(len(diff)))))
    candidates=[(a,g) for a,g,se in vals if g>se];alpha=max(candidates,key=lambda t:t[1])[0] if candidates else 0
    base,r=views(tr,te);t=z['y'][idx[te]]; pred=simplex(base+alpha*r);full=simplex(base+r)
    np.savez_compressed(OUT/'atac.npz',truth=t,base=base,full=full,selected=pred,correction=r,ids=ids[te])
    rm=lambda v:float(np.sqrt(np.mean((v-t)**2)))
    return dict(train=len(tr),test=len(te),inner=vals,alpha=alpha,rna=rm(base),full=rm(full),selected=rm(pred))
if __name__=='__main__':
    z=dict(np.load(ORIGIN/'panels/CellTag.npz'));tr=np.flatnonzero(z['split']=='train');te=np.flatnonzero(z['split']=='test')
    write('counts.json',dict(fixed_mean=report_count(z,tr,te),ATAC=fusion(z)))

