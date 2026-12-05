"""Matched tripartite assay forecasts. A masked separable kernel is the direct prediction benchmark."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.stats import rankdata
from scipy.spatial.distance import cdist

def partition(ids,k,salt):
    ids=np.asarray(ids)
    labs=sorted(set(ids),key=lambda x:hashlib.sha256((salt+str(x)).encode()).digest())
    tab={v:i%k for i,v in enumerate(labs)}
    return np.array([tab[v] for v in ids])

def normalize(x,axis=-1):
    return x/np.maximum(np.linalg.norm(x,axis=axis,keepdims=True),1.e-9)

def rbfd(X,I):
    dd=cdist(X,X,'sqeuclidean')
    v=np.median(dd[np.ix_(I,I)][np.triu_indices(len(I),1)])
    return np.exp(-dd/max(v,1e-9))

def subset_data(x,ii,jj):
    return x[np.ix_(np.asarray(ii),np.asarray(jj))]

def matrix_fit(K,L,Y,ix,jx,lam):
    y=subset_data(Y,ix,jx);observed=np.isfinite(y)
    mu=np.nanmean(y)
    y=np.where(observed,y-mu,0.)
    k=subset_data(K,ix,ix);l=subset_data(L,jx,jx)
    s,U=np.linalg.eigh(k);t,V=np.linalg.eigh(l);w=np.maximum(s,0)[:,None]*np.maximum(t,0)
    inv=1./(w+lam)
    # Fixed point is the observed entries' kernel-ridge optimum; impute missing labels
    # with the current fitted means. Keep observed entries exactly unchanged at each pass.
    filled=y.copy()
    for _ in range(30):
        a=(U@((U.T@filled@V)*inv))@V.T
        new=np.where(observed,y,filled-lam*a)
        if np.max(abs(new-filled))<1e-7:break
        filled=new
    a=(U@((U.T@filled@V)*inv))@V.T
    return K[:,ix]@a@L[jx,:]+mu

def signatures(d,reps):
    signatures=d['ref'][:,:,reps].mean(2).astype(float)
    controls=d['ctl'][:,:,reps].mean(2).astype(float)
    patients=rankdata(d['x'],axis=1)/d['x'].shape[1]
    basal=rankdata(controls,axis=2)/controls.shape[2]
    return patients,signatures,basal

def descriptors(x,r,ctrl):
    # Integrated signed change after positive/negative reference changes are
    # reweighted by the observable baseline rank difference on the same gene.
    basis=np.concatenate([np.maximum(r,0),np.minimum(r,0)],axis=1)
    control=np.concatenate([ctrl,ctrl],axis=1)
    vals=np.einsum('ig,acg->iac',x,basis,optimize=True)
    vals+=np.einsum('acg,acg->ac',1.-control,basis)[None,:,:]
    return vals/x.shape[1]

def action_kernel(r,fp,J,kind):
    a=fp.astype(float);dot=a@a.T
    chem=dot/np.maximum(1,a.sum(1)[:,None]+a.sum(1)[None,:]-dot)
    if kind=='chem':return .5*(chem+1.)
    R=r.reshape(len(r),-1)
    csr=normalize(R);direction=csr@csr.T
    if kind=='amplitude':return .5*(chem+rbfd(np.linalg.norm(r,axis=2),J))
    if kind=='angular':return .25*(chem+direction+2.)
    return .35*chem+.40*rbfd(R,J)+.15*direction+.10

def quality(y,p):
    regrets=[];pair=[];err=[];best3=[];win=[]
    for v,w in zip(y,p):
        m=np.isfinite(v)&np.isfinite(w)
        if m.sum()<3:continue
        a=v[m];b=w[m];imax=np.argmax(b);vmax=a.max()
        regrets.append(vmax-a[imax]);s=np.sort(np.flatnonzero(b>=np.sort(b)[-min(3,len(b))]))
        best3.append(vmax-a[s].max());win.append(a[imax]>=vmax-1.e-10)
        ii,jj=np.triu_indices(len(b),1);sign=np.sign((a[ii]-a[jj])*(b[ii]-b[jj]));pair.append(np.mean(.5+.5*sign));err.append(np.mean((a-b)**2))
    if not regrets:return np.inf
    return float(np.mean(regrets))

def interaction(features,res,ix,jx,scale):
    F=features-features[ix].mean(axis=0,keepdims=True)
    v=F[np.ix_(ix,jx)].reshape(-1,F.shape[-1])
    u=subset_data(res,ix,jx).ravel();valid=np.isfinite(u)
    v=v[valid];u=u[valid]
    sd=np.sqrt(np.mean(v**2,0));sd=np.maximum(sd,1e-10)
    v=v/sd;beta=np.linalg.solve(v.T@v+len(v)*scale*np.eye(v.shape[1]),v.T@u)
    return np.einsum('ijk,k->ij',F,beta/sd)

def single(x,r,ctrl,fp,Y,ix,jx,kind,lam,model):
    C=rbfd(x,ix);K=(C+.2)/1.2
    L=action_kernel(r,fp,jx,kind)
    direct=matrix_fit(K,L,Y,ix,jx,lam)
    if model=='direct':return direct
    if model=='common':
        return matrix_fit(np.ones_like(K),L,Y,ix,jx,lam)
    desc=descriptors(x,r,ctrl)
    corr=interaction(desc,Y-direct,ix,jx,.5)
    return direct+corr

def predict(d,fold,mode,reps=(0,1),poison=False):
    x,r,ctrl=signatures(d,list(reps));Y=d['y'].copy();fp=d['fp']
    pats=partition(d['id'],4,'patient-v1');drs=partition(d['scaf'],3,'scaffold-v1')
    pf,df=fold
    I=np.flatnonzero(pats!=pf);T=np.flatnonzero(pats==pf)
    J=np.flatnonzero(drs!=df) if mode=='double' else np.arange(Y.shape[1])
    A=np.flatnonzero(drs==df) if mode=='double' else np.arange(Y.shape[1])
    cold=mode=='double'
    if poison:
        Y[T,:]=999.
        if cold:Y[:,A]=999.
    i2=I[partition(d['id'][I],3,'inside-pat')!=0];it=np.setdiff1d(I,i2)
    j2=J[partition(d['scaf'][J],2,'inside-drug')!=0] if cold else J;jt=np.setdiff1d(J,j2) if cold else J
    choices=[('mixed',.3),('mixed',3.),('angular',.3),('angular',3.),('amplitude',.3),('amplitude',3.),('chem',.3),('chem',3.)]
    cand=[]
    # Both methods get the same training folds and eight alternative matched regularizers.
    for k,l in choices:
        pred=single(x,r,ctrl,fp,Y,i2,j2,k,l,'direct')
        score=quality(subset_data(Y,it,jt),subset_data(pred,it,jt))
        cand.append(score)
    choice=choices[int(np.argmin(cand))]
    k,l=choice
    direct=single(x,r,ctrl,fp,Y,I,J,k,l,'direct')
    out={'direct':direct,'chem_only':single(x,r,ctrl,fp,Y,I,J,'chem',l,'direct'),'amplitude':single(x,r,ctrl,fp,Y,I,J,'amplitude',l,'direct'),'common':single(x,r,ctrl,fp,Y,I,J,k,l,'common')}
    des=descriptors(x,r,ctrl);res=Y-direct
    out['transport']=direct+interaction(des,res,I,J,.5)
    # Keep the readout and the entire direct projection fixed for same-gene attribution.
    pg=np.random.default_rng(4207).permutation(x.shape[1])
    out['shuffle_training_genes']=direct+interaction(descriptors(x[:,pg],r,ctrl),res,I,J,.5)
    # Evaluate correction that uses another held patient's RNA; preserve the direct starting predictor.
    block=lambda v:subset_data(v,T,A)
    result={n:block(v) for n,v in out.items()}
    correction=out['transport']-direct
    result['swap_patient_update']=block(direct)+subset_data(correction,np.roll(T,1),A)
    result['swap_patient_full']=subset_data(out['transport'],np.roll(T,1),A)
    # Wrong reference at deployment, nearest-strength swaps within the held menu.
    perm=np.arange(len(r));strength=np.linalg.norm(r.reshape(len(r),-1),axis=1)
    ordered=A[np.argsort(strength[A])];groups=[ordered[i:i+2] for i in range(0,len(ordered),2)]
    if len(groups)>1 and len(groups[-1])==1:
        last=groups.pop()
        groups[-1]=np.r_[groups[-1],last]
    for g in groups:perm[g]=np.roll(g,1)
    assert np.array_equal(np.sort(perm),np.arange(len(r))) and np.all(perm[A]!=A)
    # Append deployment queries; preserve every reference input used to fit the model.
    app=np.r_[np.arange(len(r)),perm[A]]
    extra=np.arange(len(A))+len(r)
    yy=np.c_[Y,np.full((len(x),len(A)),np.nan)]
    wr=r[app];wc=ctrl[app];wf=np.concatenate([fp,fp[A]])
    wrong_direct=single(x,wr,wc,wf,yy,I,J,k,l,'direct')
    wfeats=descriptors(x,wr,wc)
    wrong_corr=interaction(wfeats,yy-wrong_direct,I,J,.5)
    result['swap_reference_direct']=subset_data(wrong_direct,T,extra)
    result['swap_reference_transport']=subset_data(wrong_direct+wrong_corr,T,extra)
    return T,A,result,dict(kind=k,lam=l,validation_regret=cand)

def run(which,mode):
    bundle={};cfg={}
    for ds in ['tupro','beat']:
        d=dict(np.load(ds+'.npz'))
        results={}
        for i in range(4):
            for j in (range(3) if mode=='double' else [0]):
                t,a,r,k=predict(d,(i,j),mode,poison=which.startswith('poison'));cfg[f'{ds}/{i}-{j}']=k
                for name,v in r.items():
                    results.setdefault(name,np.full(d['y'].shape,np.nan))[np.ix_(t,a)]=v
        for name,v in results.items():
            assert np.isfinite(v).all();bundle[ds+'/'+name]=v
    folder=Path(which);folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/(mode+'.npz'),**bundle)
    (folder/(mode+'.json')).write_text(json.dumps(cfg))

if __name__=='__main__':run(*sys.argv[1:])

