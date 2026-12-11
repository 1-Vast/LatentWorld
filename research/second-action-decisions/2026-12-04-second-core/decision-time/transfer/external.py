"""Fit using all training-study labels; score source-untouched independent patient menus."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import rankdata
from model import single,descriptors,interaction
from score import score_block,contrast

def merge(ds):
    other='beat' if ds=='tupro' else 'tupro'
    d=dict(np.load(ds+'.npz'));e=dict(np.load(other+'.npz'))
    genes=sorted(set(d['genes'])&set(e['genes']))
    idx=lambda a,k:np.array([{v:i for i,v in enumerate(a)}[s] for s in k])
    D=idx(d['genes'],genes);E=idx(e['genes'],genes)
    keys=sorted(set(d['drug'])|set(e['drug']));J=idx(keys,d['drug']);A=idx(keys,e['drug'])
    r=[];ctrl=[];fp=[]
    for key in keys:
        a,g=(d,D) if key in d['drug'] else (e,E);j=np.flatnonzero(a['drug']==key)[0]
        r.append(a['ref'][j].mean(1)[:,g]);ctrl.append(a['ctl'][j].mean(1)[:,g]);fp.append(a['fp'][j])
    r=np.array(r);ctrl=rankdata(ctrl,axis=-1)/len(genes);fp=np.array(fp)
    X=np.vstack([d['x'][:,D],e['x'][:,E]])
    X=rankdata(X,axis=1)/len(genes)
    I=np.arange(len(d['x']));T=np.arange(len(e['x']))+len(I)
    Y=np.full((len(X),len(keys)),np.nan)
    for i,yr in enumerate(d['y']):
        good=np.isfinite(yr);Y[i,J[good]]=(rankdata(yr[good])-.5)/good.sum()
    return X,r,ctrl,fp,I,J,T,A,Y,e,genes

def evaluate(src):
    x,r,ctrl,fp,I,J,T,A,Y,e,genes=merge(src)
    assert not np.any(np.isfinite(Y[T]))
    block=lambda x:x[np.ix_(T,A)]
    pred={}
    for nm,kind,spec in [('direct','mixed','direct'),('common','mixed','common'),('chem','chem','direct'),('amplitude','amplitude','direct')]:
        direct=single(x,r,ctrl,fp,Y,I,J,kind,.3,spec);pred[nm]=block(direct)
    base=single(x,r,ctrl,fp,Y,I,J,'mixed',.3,'direct')
    f=descriptors(x,r,ctrl);corr=interaction(f,Y-base,I,J,.5)
    pred['transport']=block(base+corr)
    pred['swap_patient_update']=block(base)+corr[np.ix_(np.roll(T,1),A)]
    pg=np.random.default_rng(4207).permutation(x.shape[1]);pred['shuffled_genes']=block(base+interaction(descriptors(x[:,pg],r,ctrl),Y-base,I,J,.5))
    # Chemistry stays correct; match erroneous external assays by RNA effect strength.
    order=A[np.argsort(np.linalg.norm(r[A].reshape(len(A),-1),axis=1))]
    bins=[order[j:j+2] for j in range(0,len(order),2)]
    if len(bins[-1])==1:
        last=bins.pop();bins[-1]=np.r_[bins[-1],last]
    perm=np.arange(len(r))
    for a in bins:perm[a]=np.roll(a,1)
    assert np.array_equal(np.sort(perm),np.arange(len(perm))) and np.all(perm[A]!=A)
    ext=np.arange(len(A))+len(r);ap=np.r_[np.arange(len(r)),perm[A]]
    qy=np.c_[Y,np.full((len(x),len(A)),np.nan)]
    qfp=np.concatenate([fp,fp[A]])
    wrong=single(x,r[ap],ctrl[ap],qfp,qy,I,J,'mixed',.3,'direct')
    wcor=interaction(descriptors(x,r[ap],ctrl[ap]),qy-wrong,I,J,.5)
    pred['swap_direct']=wrong[np.ix_(T,ext)];pred['swap_transport']=(wrong+wcor)[np.ix_(T,ext)]
    results={}
    for name,ix in [('all',np.ones(len(A),bool)),('represented',np.isin(A,J)),('unseen',~np.isin(A,J))]:
        y=e['y'][:,ix];z={k:v[:,ix] for k,v in pred.items()}
        results[name]={'medicines':list(e['name'][ix]),'scores':{k:score_block(y,v) for k,v in z.items()}}
        if results[name]['scores']['direct'] is not None:results[name]['paired']={k:contrast(y,z['transport'],v) for k,v in z.items() if k!='transport'}
    return pred,dict(scores=results,features=len(genes),patients=len(T))

if __name__=='__main__':
    allpred={};out={}
    for s in ('tupro','beat'):
        p,out[s]=evaluate(s)
        for k,v in p.items():allpred[s+'/'+k]=v
    np.savez_compressed('external-forecasts.npz',**allpred)
    Path('external-scores.json').write_text(json.dumps(out,indent=2))

