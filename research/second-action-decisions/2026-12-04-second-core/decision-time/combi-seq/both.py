"""Strictly remove every training combination containing either queried ingredient."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from rna import similarity,pgk
from score import krr,scores

def main():
    d=np.load('panel.npz');P=d['pairs'];Y=d['y'];m=d['m'];n=len(P);D=len(m[0])
    values={k:np.zeros_like(Y) for k in ['common','direct','direct_wrong','scalar','single_component_direct','single_component_wrong']}
    F=d['indices'];true=d['gold'];fids=d['pairs'][F];checks=[]
    single_sse={'correct':[],'wrong':[]}
    for t in range(3):
        tr=np.arange(3)!=t;mid=m[tr].mean(0);out=Y[tr].mean(0);strength=np.linalg.norm(mid,axis=1);order=np.argsort(strength);perm=np.arange(D);perm[order[::2]]=order[1::2];perm[order[1::2]]=order[::2]
        dd=((mid[:,None]-mid[None,:])**2).sum(2);scale=np.median(dd[np.triu_indices(D,1)])
        k=.65*similarity(mid,mid,scale)+.35*np.eye(D);q=.65*similarity(mid[perm],mid,scale)+.35*np.eye(D)
        G=pgk(k,P,P);W=pgk(q,P,P);eye=np.eye(n);H=cho_solve(cho_factor(G+.8*eye),eye)
        s=mid[P[:,0]]+mid[P[:,1]]
        def solve(S,T):
            I=np.flatnonzero(~S);B=np.flatnonzero(S);HI=H[np.ix_(I,I)];HB=H[np.ix_(B,I)]
            # Inverse of the retained principal covariance block by exact Schur complement.
            comp=HI-HB.T@cho_solve(cho_factor(H[np.ix_(B,B)]),HB)
            mean=out[I].mean(0)
            pred=G[np.ix_(T,I)]@comp@(out[I]-mean)+mean
            wrong=W[np.ix_(T,I)]@comp@(out[I]-mean)+mean
            if len(checks)<5:
                full=mean+G[np.ix_(T,I)]@cho_solve(cho_factor(G[np.ix_(I,I)]+.8*np.eye(len(I))),out[I]-mean)
                checks.append(float(np.max(abs(full-pred))))
            return I,mean,pred,wrong
        for drug in range(D):
            S=(P==drug).any(1);T=np.flatnonzero(S);I,mean,pred,wrong=solve(S,T)
            single_sse['correct'].append(dict(drug=str(d['drugs'][drug]),rep=t,rmse=float(np.sqrt(((pred-Y[t,T])**2).mean()))))
            single_sse['wrong'].append(dict(drug=str(d['drugs'][drug]),rep=t,rmse=float(np.sqrt(((wrong-Y[t,T])**2).mean()))))
            values['single_component_direct'][t,T]+=pred/2;values['single_component_wrong'][t,T]+=wrong/2
        for j,(a,b) in enumerate(P):
            S=np.isin(P,[a,b]).any(1);I,mean,pred,wrong=solve(S,[j])
            assert not np.isin(P[I],[a,b]).any()
            x=s[I]-s[I].mean(0)
            beta=float((x*(out[I]-mean)).sum()/max((x*x).sum(),1e-9))
            values['common'][t,j]=mean;values['direct'][t,j]=pred[0];values['direct_wrong'][t,j]=wrong[0];values['scalar'][t,j]=mean+beta*(s[j]-s[I].mean(0))
    np.savez_compressed('two-ingredient-forecast.npz',**{k:v.astype('float32') for k,v in values.items()})
    result={'independent_kernel_maxabs':max(checks),'RNA':{},'functional':{}}
    for k,v in values.items():
        z=np.sqrt(np.mean((v-Y)**2,axis=(1,2)));result['RNA'][k]=dict(rmse=np.sqrt(np.mean(z**2)),by_run=z.tolist())
    good=np.array([i['rmse']<j['rmse'] for i,j in zip(single_sse['correct'],single_sse['wrong'])]).reshape(3,D)
    s1=np.array([i['rmse'] for i in single_sse['correct']]).reshape(3,D);s2=np.array([i['rmse'] for i in single_sse['wrong']]).reshape(3,D)
    result['single_component_unaveraged']={'improved_ingredients':int(np.sum(s1.mean(0)<s2.mean(0))),'total':D,'correct':float(s1.mean()),'wrong':float(s2.mean()),'wins_by_run':good.sum(1).tolist()}
    for k in ['direct','direct_wrong']:
        X=values[k][:,F].mean(0);pred=np.zeros(len(F))
        for held in np.unique(fids):
            te=(fids==held).any(1);pred[te]+=krr(X[~te],X[te],true[~te])/2
        result['functional'][k]=scores(true,pred)
    Path('two-ingredient.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()

