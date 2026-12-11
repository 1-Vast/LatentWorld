"""Make fitted readouts portable and independently reconstruct every held score."""
from pathlib import Path
import json
import numpy as np
from model import rbfd,action_kernel,descriptors,signatures,partition

def replay():
    weights={}
    maximum=0.;total=0
    for mode in ['double','patient']:
        full=np.load('final/'+mode+'.npz')
        settings=json.loads(Path('final/'+mode+'.json').read_text())
        for src in ['tupro','beat']:
            d=dict(np.load(src+'.npz'));x,r,ctrl=signatures(d,[0,1]);Y=d['y']
            desc=descriptors(x,r,ctrl)
            for pf in range(4):
                group=partition(d['id'],4,'patient-v1');I=np.where(group!=pf)[0];T=np.where(group==pf)[0]
                for df in (range(3) if mode=='double' else [0]):
                    tag=f'{src}/{pf}-{df}';st=settings[tag];lam=st['lam']
                    g=partition(d['scaf'],3,'scaffold-v1')
                    J=np.where(g!=df)[0] if mode=='double' else np.arange(len(g));A=np.where(g==df)[0] if mode=='double' else np.arange(len(g))
                    K=(rbfd(x,I)+.2)/1.2;L=action_kernel(r,d['fp'],J,st['kind'])
                    M=Y[np.ix_(I,J)];mu=np.nanmean(M);obs=np.isfinite(M);v=np.where(obs,M-mu,0.)
                    ev,U=np.linalg.eigh(K[np.ix_(I,I)]);ew,V=np.linalg.eigh(L[np.ix_(J,J)])
                    eig=np.maximum(0,ev[:,None])*np.maximum(0,ew)
                    inp=v.copy()
                    for _ in range(30):
                        a=U@((U.T@inp@V)/(eig+lam))@V.T
                        rhs=np.where(obs,v,inp-lam*a)
                        if np.max(abs(rhs-inp))<1e-7:break
                        inp=rhs
                    coef=U@((U.T@inp@V)/(eig+lam))@V.T
                    direct=mu+K[:,I]@coef@L[J,:]
                    center=desc[I].mean(0)
                    diff=desc-center
                    S=diff[np.ix_(I,J)][obs];v=(M-direct[np.ix_(I,J)])[obs]
                    sd=np.maximum(np.sqrt(np.mean(S**2,0)),1e-10);S=S/sd
                    beta=np.linalg.solve(S.T@S+.5*len(v)*np.eye(S.shape[1]),S.T@v)/sd
                    corr=diff@beta
                    for key,h in [('direct',direct),('transport',direct+corr)]:
                        gold=full[f'{src}/{key}'][np.ix_(T,A)]
                        err=np.max(abs(h[np.ix_(T,A)]-gold));maximum=max(maximum,float(err));total+=gold.size
                    for k,v in dict(dual=coef,intercept=mu,stage_weights=beta,center=center,patients=I,drugs=J).items():weights[mode+'/'+tag+'/'+k]=v
    np.savez_compressed('weights.npz',**weights)
    return {'arrays':len(weights),'reconstructed_values':total,'maximum_abs_error':maximum}

if __name__=='__main__':
    from external import evaluate
    v=replay()
    ext=np.load('external-forecasts.npz');m=0.;events=0
    for s in ['beat','tupro']:
        preds,_=evaluate(s)
        for k,p in preds.items():
            m=max(m,float(np.max(abs(ext[s+'/'+k]-p))));events+=p.size
    v.update(external_repeat_values=events,external_repeat_maxabs=m)
    Path('audit.json').write_text(json.dumps(v,indent=2))
    print(v)

