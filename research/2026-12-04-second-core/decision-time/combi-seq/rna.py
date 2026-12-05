"""Held-pair/held-ingredient RNA prediction. Each target is an independent experiment."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.linalg import cho_factor,cho_solve

def local(a,b):
    return np.stack([a+b, np.minimum(np.maximum(a,0),np.maximum(b,0))+np.maximum(np.minimum(a,0),np.minimum(b,0)), np.sqrt(np.abs(a*b))*np.sign(a*b)],axis=2)

def weights(x,y):
    center=x.mean(0);mean=y.mean(0);z=x-center
    # Independent per-gene coefficients, with scale-aware ridge for the few features per gene.
    gram=np.einsum('ngp,ngq->gpq',z,z)
    pen=np.diagonal(gram,axis1=1,axis2=2)*.15+1e-4
    gram+=np.eye(x.shape[2])[None]*pen[:,:,None]
    rhs=np.einsum('ngp,ng->gp',z,y-mean)
    return center,mean,np.linalg.solve(gram,rhs[...,None])[...,0]

def eval_linear(q,terms):
    center,mean,w=terms
    return mean+np.einsum('sgp,gp->sg',q-center,w)

def similarity(a,b,scale):
    n=(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T
    return np.exp(-np.maximum(n,0)/max(scale,1.e-9))

def pgk(s,p,q):
    a,b=p.T;c,d=q.T
    ac=s[np.ix_(a,c)];bd=s[np.ix_(b,d)];ad=s[np.ix_(a,d)];bc=s[np.ix_(b,c)]
    return .25*(ac+bd+ad+bc)+.5*(ac*bd+ad*bc)

def predict(M,mean_y,p,I,T,perm):
    A,B=p.T;v=M[A];u=M[B];sumref=v+u
    y=mean_y[I];a=sumref[I];yc=y-y.mean(0);ac=a-a.mean(0)
    coef=float((ac*yc).sum()/max((ac*ac).sum(),1e-9))
    F=local(v,u);wm=weights(F[I],y);wg=weights(F[I,:,:1],y)
    known=np.unique(p[I]);sq=np.sum((M[known,None]-M[None,known])**2,axis=-1);scale=np.median(sq[np.triu_indices(len(known),1)])
    G=.65*similarity(M,M,scale)+.35*np.eye(len(M))
    K=pgk(G,p[I],p[I]);alpha=cho_solve(cho_factor(K+np.eye(len(I))*.8,check_finite=False),yc,check_finite=False)
    def kernel(n):
        return y.mean(0)+pgk(.65*similarity(M[n],M,scale)+.35*np.eye(len(M)),p[T],p[I])@alpha
    simple=y.mean(0)+coef*(sumref[T]-a.mean(0))
    return {'zero':np.zeros_like(simple),'common':np.broadcast_to(y.mean(0),simple.shape),'sum':sumref[T],'half_sum':.5*sumref[T],'calibrated_sum':simple,'gene_shrink':eval_linear(F[T,:,:1],wg),'interaction':eval_linear(F[T],wm),'kernel':kernel(np.arange(len(M))),'kernel_swapped':kernel(perm),'interaction_swapped':eval_linear(local(M[perm[A[T]]],M[perm[B[T]]]),wm)}, dict(intercept=y.mean(0),kernel_dual=alpha,interaction=wm[2],gene_shrink=wg[2],scale=scale,scalar=coef,ids=I)

def run(where):
    d=np.load('panel.npz');y=d['y'];m=d['m'];p=d['pairs'];rep,nn,g=y.shape;outs={};coeff={};counters={}
    for t in range(rep):
        train=np.arange(rep)!=t;M=m[train].mean(0);V=y[train].mean(0)
        amp=np.linalg.norm(M,axis=1);o=np.argsort(amp);perm=np.arange(len(M));perm[o[::2]]=o[1::2];perm[o[1::2]]=o[::2]
        allidx=np.arange(nn)
        part=np.array([int(hashlib.sha256(('/'.join(z)).encode()).hexdigest()[:8],16)%5 for z in d['names']])
        for scheme,nfold in [('pair',5),('drug',len(M))]:
            for f in range(nfold):
                held=(part==f) if scheme=='pair' else (p==f).any(1)
                I=allidx[~held];T=allidx[held]
                Vlocal=V.copy()
                if where=='poison':Vlocal[held]=885.
                pred,w=predict(M,Vlocal,p,I,T,perm)
                for k,v in pred.items():
                    name=scheme+'/'+k;arr=outs.setdefault(name,np.zeros_like(y));arr[t,T]+=v/(2 if scheme=='drug' else 1)
                if scheme=='drug':
                    # Keep the argument-specific cold forecast for functional attribution.
                    fo=np.where(np.isin(T,d['indices']))[0]
                    if len(fo):
                        for k in ('kernel','interaction','gene_shrink','calibrated_sum'):
                            q=outs.setdefault('functional/'+k,np.zeros((rep,len(M),12,g)))
                            ix={v:i for i,v in enumerate(d['indices'])}
                            for j in fo:q[t,f,ix[T[j]]]=pred[k][j]
                if where=='fit' and scheme=='pair':
                    for key,val in w.items():coeff[f'{t}/{f}/{key}']=val
    outs['real_other_runs']=np.stack([y[np.arange(rep)!=t].mean(0) for t in range(rep)])
    out=Path(where);out.mkdir(exist_ok=True)
    np.savez_compressed(out/'forecast.npz',**{k:v.astype('float32') for k,v in outs.items()})
    if coeff:np.savez_compressed(out/'weights.npz',**coeff)
if __name__=='__main__':run(sys.argv[1])

