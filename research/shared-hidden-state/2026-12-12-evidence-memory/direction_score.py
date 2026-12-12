"""Final scoring after closing blind and observed-restart predictions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from biddy_geometry import diagnose
from biddy_joint import heads,truth,wrong
from biddy_state import OLD
from direction_fit import FOLDS,ROOT,SEEDS,packets,sha,write
from direction_predict import packdir,verify


def read(p):
    with np.load(p,allow_pickle=False) as data:
        return dict(data)


def methods(file):
    return {str(m):dict(y=y.astype(float),p=p) for m,y,p in zip(file['names'],file['y'],file['p'])}


def archive(j,d,f):
    take=np.flatnonzero(d['n'][:,1]>=2)
    order=take[np.argsort(d['id'][take])]
    folder=OLD/'frozen'/f'Biddy-D9-fold{j}'
    assert sha(folder/'pred.npz')==(folder/'pred.sha256').read_text().strip()
    old=read(folder/'pred.npz')
    assert old['classes'].tolist()==['Failed','Others','Reprogrammed']
    assert old['ids'].tolist()==[f'BiddyD0_{v}' for v in d['id'][order]]
    checks={}
    for k,x in [('z',f['direct']),('z0',f['ztest']),('p',methods(f)['direct']['p'])]:
        diff=float(np.max(np.abs(x[order]-old[k])))
        assert diff<2.e-5,(k,diff)
        checks[k]=diff
    return dict(n=len(order),max_abs=checks,sha256=sha(folder/'pred.npz'))


def frame(d,fold,seed,tier,method):
    return dict(fold=fold,seed=seed,tier=tier,method=method,mid=d['n'][:,0],end=d['n'][:,1],
                **{k:d[k] for k in ('row','component','linked','largest')})


def cosine(a,b):
    aa=np.linalg.norm(a,axis=1)
    bb=np.linalg.norm(b,axis=1)
    return np.where(bb<1.e-8,np.nan,np.where(aa<1.e-8,0.,np.sum(a*b,axis=1)/np.maximum(aa*bb,1.e-20)))


def rna(x,d,tr,y,seen):
    r={}
    good=d['n']>0
    measured=np.where(good[:,:,None],d['y'].astype(float),np.nan)
    labels=np.where((tr['n']>0)[:,:,None],tr['y'].astype(float),np.nan)
    z=x.astype(float)
    a=tr['x'].astype(float)
    for i,k in enumerate(('12','end')):
        if seen and i==0:
            continue
        pred=y[:,i,:128]
        target=measured[:,i,:128]
        r['mse'+k]=((pred-target)**2).mean(1)
        r['other'+k]=((y[:,i,128:]-measured[:,i,128:])**2).mean(1)
        center=np.nanmean(labels[:,i,:128],0)
        avg=np.nanmean(labels[:,i,:128]-a,0)
        r['cos'+k]=cosine(pred-z,target-z)
        r['res'+k]=cosine(pred-z-avg,target-z-avg)
        offset=pred-center
        offset[np.linalg.norm(offset,axis=1)<1.e-6]=0.
        r['future'+k]=cosine(offset,target-center)
        r['length'+k]=(np.linalg.norm(pred-z,axis=1)-np.linalg.norm(target-z,axis=1))**2
        r['prediction_zero'+k]=np.where(good[:,i],(np.linalg.norm(pred-z,axis=1)<1.e-8)*1.,np.nan)
        cutoff=np.nanmedian(np.linalg.norm(labels[:,i,:128]-a,axis=1))
        r['high'+k]=np.where(np.linalg.norm(target-z,axis=1)>=cutoff,r['cos'+k],np.nan)
        wrong_future=target.copy()
        wrong_future[good[:,i]]=np.roll(target[good[:,i]],1,axis=0)
        r['permuted'+k]=cosine(pred-z,wrong_future-z)
        r['permuted_mse'+k]=((pred-wrong_future)**2).mean(1)
    if not seen:
        pi=y[:,1,:128]-y[:,0,:128]
        yi=measured[:,1,:128]-measured[:,0,:128]
        means=np.nanmean(labels[:,1,:128]-labels[:,0,:128],0)
        r['cos2']=cosine(pi,yi)
        r['res2']=cosine(pi-means,yi-means)
        r['length2']=(np.linalg.norm(pi,axis=1)-np.linalg.norm(yi,axis=1))**2
    return r


def fate(d,tr,p):
    out={}
    for key,label in (('counts','ce'),('atac','atac_ce')):
        if key not in d:
            continue
        c=d[key].astype(float)
        f=c/np.where(c.sum(1)>0,c.sum(1),np.nan)[:,None]
        out[label]=-(f*np.log(p)).sum(1)
        if key=='counts':
            out['brier']=1.-2*(f*p).sum(1)+(p*p).sum(1)
            out['brier_freq']=((f-p)**2).sum(1)
    take=d['counts'].sum(1)>=2
    c=d['counts'][take]
    if len(c):
        actual,other=truth(c),wrong(c,d['component'][take])
        for name,model in heads(p[take],tr['counts']).items():
            np.testing.assert_allclose(model.sum(2),p[take],rtol=1.e-10,atol=1.e-12)
            for prefix,obs in [('pair_',actual),('wrong_',other)]:
                loss=np.full(len(p),np.nan)
                loss[take]=-(np.log(model)*obs).sum((1,2))
                out[prefix+name]=loss
    return out


def scores(tr,x,d,j,seed,tier,tables):
    for name,m in tables.items():
        out=frame(d,j,seed,tier,name)
        out.update(rna(x,d,tr,m['y'],tier=='seen' or name=='D0'))
        out.update(fate(d,tr,m['p']))
        yield pd.DataFrame(out)


def geometry(tr,x,d,zt,zq,j,seed,tier,model):
    args=[np.where((d['n'][:,i]>0)[:,None],d['y'][:,i,:128],np.nan) for i in (0,1)]
    for i in (0,1):
        keep=tr['n'][:,i]>0
        args.append((tr['y'][keep,i,:128].astype(float)-tr['x'][keep]).mean(0))
    result=diagnose(tr['x'],x,zt,zq,*args)
    return pd.DataFrame(dict(**frame(d,j,seed,tier,model),
                             **{k.replace('28','end'):v for k,v in result.items()}))


def legal_swaps(m,d,idx):
    ids=np.arange(len(idx[0]))
    legal=d['component'][idx]!=d['component'][None]
    assert legal.any(0).all()
    k=legal.argmax(0)
    for mode in ('T','Ta'):
        pool=[m.pop(mode+'_near'+str(w)) for w in range(len(idx))]
        m[mode+'_near']=pool[0]
        m[mode+'_external']={a:np.stack([p[a] for p in pool])[k,ids] for a in ('p','y')}
    return int((k>0).sum())


def run(name):
    verify(name,'blind')
    verify(name,'seen')
    metrics=[]
    geo=[]
    audit={}
    for j in range(FOLDS[name]):
        info={}
        if name=='biddy':
            tr,q,d=[packets(name,j,k,'legacy') for k in ('train','query','score')]
            f=read(packdir(name,j,'legacy')/'archive.npz')
            info['legacy']=archive(j,d,f)
            metrics.extend(scores(tr,q['x'],d,j,0,'legacy',methods(f)))
            geo.append(geometry(tr,q['x'],d,f['ztrain'],f['ztest'],j,0,'legacy','archive'))
        tr,q,d=[packets(name,j,k) for k in ('train','query','score')]
        x=q['x']
        blind,seen=[packdir(name,j,k) for k in ('blind','seen')]
        fixed,g=[read(r/'fixed.npz') for r in (blind,seen)]
        idx=g['idx']
        np.testing.assert_array_equal(idx,np.flatnonzero(d['n'][:,0]>0))
        target={k:v[idx] for k,v in d.items()}
        metrics.extend(scores(tr,x,d,j,0,'blind',methods(fixed)))
        metrics.extend(scores(tr,x[idx],target,j,0,'seen',methods(g)))
        info['max_null_logit']=0.
        for seed in SEEDS:
            f=read(blind/f'{seed}.npz')
            m=methods(f)
            info['nearest_changed']=legal_swaps(m,d,fixed['nearest'])
            for mode in ('T','Ta'):
                np.testing.assert_array_equal(m[mode]['p'],m[mode+'_null']['p'])
                info['max_null_logit']=max(info['max_null_logit'],float(f[mode+'_null_err']))
            for mode in ('D','Da','T','Ta'):
                geo.append(geometry(tr,x,d,f[mode+'_train'],f[mode+'_z'],j,seed,'blind',mode))
            metrics.extend(scores(tr,x,d,j,seed,'blind',m))
            metrics.extend(scores(tr,x[idx],target,j,seed,'seen',methods(read(seen/f'{seed}.npz'))))
            print(j,seed,flush=True)
        audit[j]=info
    for k,frames in [('loss',metrics),('local',geo)]:
        df=pd.concat(frames,ignore_index=True)
        assert not df.duplicated(['fold','tier','row','method','seed']).any()
        np.savez_compressed(ROOT/name/f'{k}.npz',**{c:df[c].to_numpy(dtype=str if df[c].dtype=='object'
                             else None) for c in df})
    write('evidence/'+name+'_closure.json',audit)


if __name__=='__main__':
    run(sys.argv[1])
