import argparse, itertools, json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import erf
from scipy.stats import spearmanr

ALPHAS = (.03, .3, 3.)
GRIDS = [(kind, a) for kind in ('linear','rbf') for a in ALPHAS]


def center_gram(x, xt, kind):
    center = x.mean(axis=0)
    z,zt = x-center,xt-center
    normalizer = max(np.mean(np.sum(z*z,axis=1)), 1e-16)
    k, cross = (z@z.T)/normalizer, (zt@z.T)/normalizer
    if kind == 'rbf':
        d0 = np.diag(k)
        k = np.exp(-.5*np.maximum(0,d0[:,None]+d0-2*k))
        cross = np.exp(-.5*np.maximum(0,(zt*zt).sum(axis=1)[:,None]/normalizer+d0-2*cross))
    return k,cross


def temporal_ridge(x,y,test,kind='linear',alpha=.3):
    k,cross = center_gram(x,test,kind)
    weights = np.linalg.solve(k + alpha*np.eye(len(k)), y-y.mean(axis=0))
    return y.mean(axis=0) + cross@weights


def pairwise_input(v,train, pairs, all_pairs, mode, identities):
    z=v-v[train].mean(axis=0)
    g=z@z.T/max((z[train]**2).sum(axis=1).mean(),1e-16)
    if mode=='rbf':
        d=np.diag(g)
        g=np.exp(-.5*np.maximum(0,d[:,None]+d-2*g))
    a,b=all_pairs.T
    i,j=pairs.T
    def block(mat,x,u):
        return mat[x[:,None],u[None,:]]
    # Additive & symmetric second-order interactions form a positive-semidefinite pair kernel.
    total = (block(g,a,i)+block(g,a,j)+block(g,b,i)+block(g,b,j))/2
    joint = (block(g,a,i)*block(g,b,j)+block(g,a,j)*block(g,b,i))/2
    ident=(identities[:,None]==identities).astype(float)
    common=(block(ident,a,i)+block(ident,a,j)+block(ident,b,i)+block(ident,b,j))/2
    return common+total+joint


def pair_scores(k, y, alpha):
    n=len(y)
    tr=k[:n]
    # Standard kernel ridge with unpenalized intercept via centering.
    kc=k - tr.mean(axis=0) - k.mean(axis=1,keepdims=True) + tr.mean()
    return y.mean()+kc[n:]@np.linalg.solve(kc[:n]+np.eye(n)*alpha, y-y.mean())


def corr(x,b):
    if not x.std() or not b.std():
        return 0.
    return np.corrcoef(x,b)[0,1]


def summarize_scores(p,y,sem):
    n=len(y)
    regrets,hits,cor,by_anchor=[],[],[],[]
    for h in range(n):
        ids=np.flatnonzero(np.arange(n)!=h)
        subset=p[h,ids]
        chosen=ids[np.isclose(subset,subset.max(),rtol=0,atol=1e-10)]
        regret=float(np.max(y[h,ids])-np.mean(y[h,chosen]))
        hit=float(np.mean(y[h,chosen] == np.max(y[h,ids])))
        rho=float(spearmanr(subset,y[h,ids]).statistic) if np.ptp(subset)>1e-10 else 0.
        regrets.append(regret); hits.append(hit); cor.append(rho)
        by_anchor.append(dict(chosen=chosen.tolist(),regret=regret,hit=hit,rho=rho))
    ii,jj=np.triu_indices(n,1)
    v=(p+p.T)[ii,jj]/2
    actual,s=y[ii,jj],sem[ii,jj]
    l,r=np.triu_indices(len(v),1)
    pc=np.mean(.5*(1+np.sign(v[l]-v[r])*erf((actual[l]-actual[r])/np.sqrt(s[l]**2+s[r]**2))))
    return dict(regret=float(np.mean(regrets)), hit=float(np.mean(hits)), mean_spearman=float(np.mean(cor)), unique_spearman=float(spearmanr(v,actual).statistic) if np.ptp(v)>1e-10 else 0., pc_index=float(pc), anchor=by_anchor)


class Study:
    def __init__(self,x,y):
        self.x=x
        self.y=y
        self.all=tuple(range(len(x)))

    @lru_cache(None)
    def time(self,train,h):
        tr=np.array(train)
        z=self.x[tr]
        start=self.x[h,0:1]
        design=np.concatenate((z[:,0],z[:,1]))
        increment=np.concatenate((2*(z[:,1]-z[:,0]),z[:,2]-z[:,1]))
        def step(current):
            return temporal_ridge(design,increment,current)
        mid=start+.5*step(start)
        skip=start+(z[:,1]-z[:,0]).mean(axis=0)
        return np.stack((start[0],mid[0],(mid+step(mid))[0],skip[0],(skip+step(skip))[0]))

    def switched(self,train,h):
        tr=np.array(train)
        z=self.x[tr]
        design=np.concatenate((z[:,0],z[:,1]))
        increment=np.concatenate((2*(z[:,1]-z[:,0]),z[:,2]-z[:,1]))
        start=self.x[h,0]
        mids=np.stack([start+self.time(tuple(i for i in train if i!=d),d)[1]-self.x[d,0] for d in train])
        finals=mids+temporal_ridge(design,increment,mids)
        return np.stack((np.repeat(start[None,:],len(train),axis=0),mids,finals),axis=1)

    @lru_cache(None)
    def predictions(self,train,h,mode,extra=False):
        tr=np.array(train)
        # Fit the functional head exclusively on the real pair labels of training drugs.
        pairs=np.array(list(itertools.combinations(train,2)))
        val=self.y[pairs[:,0],pairs[:,1]]
        ids=list(train)+[h]
        if mode=='early':
            v=self.x[ids,0]
        elif mode=='observed':
            v=self.x[ids].reshape(len(ids),-1)
        elif mode=='direct_time':
            profiles=[]
            for d in ids:
                fit=np.array([i for i in train if i!=d])
                # Same two measured training futures, independently predicted from 6 h.
                x0=self.x[d,0:1]
                goals=self.x[fit,1:].reshape(len(fit),-1)
                later=temporal_ridge(self.x[fit,0],goals,x0)[0]
                profiles.append(np.concatenate((x0[0],later)))
            v=np.stack(profiles)
        else:
            profiles=[]
            for d in ids:
                u=self.time(tuple(i for i in train if i!=d),d)
                profiles.append(u[[0,1,2]])
            v=np.array(profiles)
            if extra:
                u=self.time(train,h)
                skipped=u[[0,3,4]]
                alterations=np.concatenate((skipped[None],self.switched(train,h)))
                v=np.concatenate((v,alterations))
            v=v.reshape(len(v),-1)
        train_local=np.arange(len(tr))
        test_local=np.arange(len(tr),len(v))
        pp=np.array(list(itertools.combinations(train_local,2)))
        tt=np.array([(t,b) for t in test_local for b in train_local])
        allp=np.concatenate((pp,tt))
        identity=np.array(ids+[h]*(len(v)-len(ids)))
        groups=[]
        for kind in ('linear','rbf'):
            k=pairwise_input(v,train_local,pp,allp,kind,identity)
            for a in ALPHAS:
                groups.append(pair_scores(k,val,a).reshape(len(test_local),len(train)))
        return np.array(groups)

    def choose(self,train,mode):
        dev=np.zeros((len(GRIDS),2))
        for h in train:
            it=tuple(i for i in train if i!=h)
            g=self.predictions(it,h,mode)[:,0]
            gold=self.y[h,list(it)]
            for k,sc in enumerate(g):
                top=np.isclose(sc,sc.max(),rtol=0,atol=1e-10)
                dev[k] += [gold.max()-gold[top].mean(), ((sc-gold)**2).mean()]
        return min(range(len(GRIDS)),key=lambda k:tuple(dev[k]))

    def direct_rna(self,tr,h,kind,alpha):
        z=self.x[list(tr)]
        return temporal_ridge(z[:,0],z[:,2],self.x[h,0:1],kind,alpha)[0]

    def run(self):
        n=len(self.x)
        modes=['common','early_corr','early_top100','observed_corr','generated_corr','early','open','direct_time','observed','skip','swapped','global']
        pred={s:np.full((n,n),np.nan) for s in modes}
        rna={s:[] for s in ['persist','population_shift','shared_time','skip','direct']}
        picks={}
        for h in self.all:
            tr=tuple(i for i in self.all if i!=h)
            pred['global'][h,list(tr)]=0.
            pred['common'][h,list(tr)]=[np.mean([self.y[j,i] for i in tr if i!=j]) for j in tr]
            e=self.x[:,0]
            for j in tr:
                pred['early_corr'][h,j]=corr(e[h],e[j])
                keep=np.union1d(np.argsort(abs(e[h]))[-100:],np.argsort(abs(e[j]))[-100:])
                pred['early_top100'][h,j]=corr(e[h,keep],e[j,keep])
                pred['observed_corr'][h,j]=corr(self.x[h].ravel(),self.x[j].ravel())
                z_h=self.time(tr,h)[:3]; z_j=self.time(tuple(i for i in tr if i!=j),j)[:3]
                pred['generated_corr'][h,j]=corr(z_h.ravel(),z_j.ravel())
            picks[str(h)]={}
            for mode in ['early','open','direct_time','observed']:
                k=self.choose(tr,mode)
                picks[str(h)][mode]=GRIDS[k]
                out=self.predictions(tr,h,mode,mode=='open')[k]
                pred[mode][h,list(tr)] = out[0]
                if mode=='open':
                    pred['skip'][h,list(tr)]=out[1]
                    pred['swapped'][h,list(tr)]=out[2:].mean(axis=0)
            def time_loss(g):
                return np.mean([((self.direct_rna(tuple(i for i in tr if i!=j),j,*g)-self.x[j,2])**2).mean() for j in tr])
            best=min(GRIDS,key=time_loss)
            picks[str(h)]['rna_direct']=best
            z=self.time(tr,h)
            pr={'persist':e[h],'population_shift':e[h]+(self.x[list(tr),2]-e[list(tr)]).mean(axis=0),'shared_time':z[2],'skip':z[4],'direct':self.direct_rna(tr,h,*best)}
            for name,f in pr.items():
                rna[name].append(float(np.sqrt(np.mean((f-self.x[h,2])**2))))
        return pred,rna,picks


def main():
    par=argparse.ArgumentParser()
    par.add_argument('mode',choices=['low','averaged'])
    z=par.parse_args()
    data=np.load('expression-gold.npz')
    st=Study(data[z.mode],data['y'])
    preds,rna,picks=st.run()
    summary={m:summarize_scores(p,data['y'],data['sem']) for m,p in preds.items()}
    out=dict(drugs=data['names'].tolist(),rna=rna,selected=picks,utility=summary)
    Path('results-'+z.mode+'.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    np.savez_compressed('predictions-'+z.mode+'.npz',**preds)
    for m,score in summary.items():
        print(m,*[f'{score[key]:.4f}' for key in ['regret','hit','mean_spearman','unique_spearman','pc_index']])
    print('rna',{k:round(float(np.mean(a)),5) for k,a in rna.items()})


if __name__ == '__main__':
    main()

