"""Compare interaction residual calibration with equal-information component means."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from rna import similarity,pgk

def selector(target,base,g,h=None):
    # Grid minimization of squared error, evaluated through five scalar inner products.
    if h is None:h=np.zeros((1,1))
    e=target-base
    b=float(np.sum(e*g));c=float(np.sum(e*h));q=float(np.sum(g*g))*len(e)/len(g)
    s=float(np.sum(h*h))*len(e)/len(h);v=float(np.sum(g*h))*len(e)/max(len(g),len(h))
    grid=(0.,.25,.5,1.);options=[(i,j) for i in grid for j in (grid if h.shape!= (1,1) else (0.,))]
    return min(options,key=lambda a:a[0]**2*q+a[1]**2*s+2*a[0]*a[1]*v-2*a[0]*b-2*a[1]*c)

def component(data,itr,ite,dim,perm):
    n=len(data);total=data.sum(0);counts=np.bincount(itr.ravel(),minlength=dim)
    tab=np.zeros((dim,data.shape[1]))
    np.add.at(tab,itr[:,0],data);np.add.at(tab,itr[:,1],data)
    g0=(total-data)/(n-1);g1=total[None]/n
    train=np.zeros_like(data);test=np.zeros((len(ite),data.shape[1]));swp=np.zeros_like(test)
    for i in range(2):
        j=itr[:,i];count=counts[j]-1
        train+=np.where((count>0)[:,None],(tab[j]-data)/np.maximum(count[:,None],1)-g0,0.)
        for tt,out in [(ite[:,i],test),(perm[ite[:,i]],swp)]:
            count=counts[tt]
            out+=np.where((count>0)[:,None],tab[tt]/np.maximum(count[:,None],1)-g1,0.)
    return g0,g1,train,test,swp

def run():
    d=np.load('panel.npz');Y=d['y'];M=d['m'];P=d['pairs'];n=len(P);D=len(M[0]);outs={};coef={}
    part=np.array([int(hashlib.sha256('/'.join(z).encode()).hexdigest()[:8],16)%5 for z in d['names']])
    def store(s,k,t,T,v,mass):
        z=outs.setdefault(s+'/'+k,np.zeros(Y.shape,dtype='float32'));z[t,T]+=v.astype('float32')*mass
    for t in range(3):
        tr=np.arange(3)!=t;V=Y[tr].mean(0);m=M[tr].mean(0);S=m[P[:,0]]+m[P[:,1]];delta=V-S
        strength=np.argsort(np.linalg.norm(m,axis=1));perm=np.arange(D);perm[strength[::2]]=strength[1::2];perm[strength[1::2]]=strength[::2]
        dd=((m[:,None]-m[None,:])**2).sum(2);sc=np.median(dd[np.triu_indices(D,1)])
        k=.65*similarity(m,m,sc)+.35*np.eye(D);K=pgk(k,P,P);Hi=cho_solve(cho_factor(K+.8*np.eye(n)),np.eye(n))
        for tag,sets in [('pair',[(part==i,part==i) for i in range(5)]),('one',[(q,q) for j in range(D) for q in [(P==j).any(1)]]),('both',[(np.isin(P,ab).any(1),np.arange(n)==j) for j,ab in enumerate(P)])]:
            for fold,(held,test) in enumerate(sets):
                I=np.where(~held)[0];T=np.where(test)[0];H=np.where(held)[0]
                F=Hi[np.ix_(H,I)]
                a=Hi[np.ix_(I,I)]-F.T@cho_solve(cho_factor(Hi[np.ix_(H,H)]),F)
                mean=V[I].mean(0);cen=V[I]-mean
                # This expression accounts for the global intercept when one training pair is removed.
                diag=np.diag(a)[:,None];train_direct=V[I]-(a@cen)/diag-cen/(len(I)-1)*a.sum(1)[:,None]/diag
                direct=mean+(K[np.ix_(T,I)]@a)@cen
                mass=.5 if tag=='one' else 1
                g0,g1,h0,h1,wrong=component(delta[I],P[I],P[T],D,perm)
                yg,yg1,yh,yh1,_=component(V[I],P[I],P[T],D,perm)
                mod={'direct':direct,'single_sum':S[T],'global_residual_full':S[T]+g1,'component_residual_full':S[T]+g1+h1,'row_column_direct_full':yg1+yh1}
                noinfo=tag=='both'
                # Paired targets are hidden before choosing the shrinkage weights.
                ag,bg=selector(V[I],S[I],g0,None if noinfo else h0)
                ad,bd=selector(V[I],train_direct,g0,None if noinfo else h0)
                gain,_=selector(V[I],train_direct,g0)
                hscale,_=selector(V[I],yg,yh)
                mod.update(residual_calibrated=S[T]+ag*g1+bg*h1,kernel_calibrated=direct+ad*g1+bd*h1,kernel_global_only=direct+gain*g1,kernel_wrong_component=direct+ad*g1+bd*(wrong if not noinfo else 0),row_column_direct_shrunk=yg1+hscale*yh1)
                for key,left,right in [
                    ('whole_global',S[I]+g0,S[T]+g1),
                    ('whole_component',S[I]+g0+(0 if noinfo else h0),S[T]+g1+h1),
                    ('direct_row_column',yg+hscale*yh,yg1+hscale*yh1)]:
                    mix,_=selector(V[I],train_direct,left-train_direct)
                    mod[key+'_to_kernel']=direct+mix*(right-direct)
                    if key=='whole_component':
                        mod['whole_wrong_component_to_kernel']=direct+mix*(S[T]+g1+(0 if noinfo else wrong)-direct)
                coef[f'{tag}/{t}/{fold}']=[ag,bg,ad,bd,gain,hscale]
                for name,val in mod.items():store(tag,name,t,T,val,mass)
    scores={}
    for k,z in outs.items():
        ss=(z-Y)**2;scores[k]={'rmse':float(np.sqrt(ss.mean())),'by_replicate':np.sqrt(ss.mean((1,2))).tolist()}
    Path('calibration.json').write_text(json.dumps(scores,indent=2))
    Path('calibration-coefficients.json').write_text(json.dumps(coef))
    np.savez_compressed('calibration-forecasts.npz',**outs)
if __name__=='__main__':run()

