"""A sampled Galton–Watson process and a nonparametric full-RNA joint prediction baseline."""
import sys
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import logsumexp,gammaln
from model import Study,nb,blend,likelihood


@lru_cache(maxsize=6)
def stirling(n):
    table=np.full((n+1,n+1),-np.inf);table[0,0]=0
    for i in range(1,n+1):
        j=np.arange(1,i+1)
        table[i,j]=np.logaddexp(table[i-1,j-1],np.log(j)+table[i-1,j])
    return table


def branching(y,m1,m2,k,retain):
    y1,y2=y.T
    lp1=nb(y1,m1,k)
    # U|Y1~Gamma(k+Y1,k+m1). Unsampled viable cells V|U~Poisson(retain*m1*U).
    # Each V generates Poisson(g) observed terminal descendants.
    a=k+y1; g=m2/(retain*m1)
    p=(k+m1)/(k+m1+retain*m1)
    logq=np.log1p(-p)-g; logpt=np.log(-np.expm1(logq)); table=stirling(int(y2.max()))
    b=np.zeros(len(y2))
    for count in np.unique(y2):
        mask=y2==count; j=np.arange(count+1)[None,:]
        terms=table[count,:count+1]+gammaln(a[mask,None]+j)-gammaln(a[mask,None])+j*(logq-logpt)[mask,None]
        b[mask]=count*np.log(g[mask])-gammaln(count+1)+a[mask]*(np.log(p[mask])-logpt[mask])+logsumexp(terms,axis=1)
    return np.stack([-(lp1+b),-b],1)


def empirical(st,tr,te,k,weight):
    base,means,sh=st.compute(tr,te);m=means[24]
    zero=np.zeros(len(te))
    l,c=likelihood(st.n[te,1:],m[:,0],m[:,1],zero,sh[0],sh[1],.5,.35,'gamma')
    dist=st.dc[np.ix_(te,tr)]+6*st.dx[np.ix_(te,tr)]/max(1e-8,np.median(st.dx[np.ix_(tr,tr)]))
    k=min(k,len(tr));ix=np.argpartition(dist,k-1,axis=1)[:,:k];vals=np.take_along_axis(dist,ix,axis=1)
    ww=np.exp(-(vals-vals.min(1,keepdims=True))/np.maximum(vals.max(1,keepdims=True)-vals.min(1,keepdims=True),.25))
    ww/=ww.sum(1,keepdims=True); same=st.n[tr,1:][ix]==st.n[te,1:][:,None,:]
    with np.errstate(divide='ignore'):
        j=blend(np.log((ww*same.all(2)).sum(1)),-l,weight)
        mid=blend(np.log((ww*same[:,:,0]).sum(1)),-l+c,weight)
    return np.stack([-j,-j+mid],1)


def run(name):
    st=Study(name+'.npz');ix=np.arange(len(st.n))
    cfg={'sampled branching':[(keep,disp) for keep in [1.,3.,10.,30.] for disp in [.3,1.,3.]],
         'empirical joint':[(k,mix) for k in [8,24,96,10000] for mix in [.2,.5,.8,.95]]}
    def predict(a,b,n,c):
        if n=='empirical joint':return empirical(st,a,b,*c)
        m,allmeans,s=st.compute(a,b);return branching(st.n[b,1:],m[:,0],m[:,1],c[1]*s[0],c[0])
    scores={n:np.empty((len(ix),2)) for n in cfg};choices={}
    for f in np.unique(st.f):
        tr=ix[st.f!=f];te=ix[st.f==f];choices[int(f)]={}
        for n,cs in cfg.items():
            loss=np.zeros(len(cs))
            for i in np.unique(st.f[tr]):
                a=tr[st.f[tr]!=i];b=tr[st.f[tr]==i]
                for j,c in enumerate(cs):loss[j]+=predict(a,b,n,c)[:,0].mean()
            c=cs[loss.argmin()];choices[int(f)][n]=c;scores[n][te]=predict(tr,te,n,c)
    group=st.b if st.external else st.u
    means={n:np.mean([s[group==b].mean(0) for b in sorted(set(group))],0).tolist() for n,s in scores.items()}
    np.savez_compressed(name+'-prior-pred.npz',**scores)
    Path(name+'-prior.json').write_text(json.dumps(dict(scores=means,choices=choices),indent=2)); print(name,means,flush=True)


if __name__=='__main__':
    for n in sys.argv[1:]:run(n)
