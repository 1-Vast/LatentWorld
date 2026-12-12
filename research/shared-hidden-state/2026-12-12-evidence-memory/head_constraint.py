"""Change a frozen endpoint toward two non-oracle references. Never feed changes back."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax

from direction_fit import SEEDS,FOLDS,ROOT,packets,scaling,checkpoint,sha,write
from direction_predict import packdir,verify
from direction_readout import pack
from direction_score import read
from direction_summary import save


TARGET=Path('studies/head_constraint')


def moves(z,A,W,residual):
    _,s,V=np.linalg.svd(W-W.mean(0),full_matrices=True)
    assert (s>s.max()*1.e-8).sum()==2
    N=V[2:].T
    assert np.linalg.matrix_rank(A)==12 and np.linalg.matrix_rank(A@N)==10
    fixed=z+residual@np.linalg.pinv(A@N).T@N.T
    free=z+residual@np.linalg.pinv(A).T
    return np.stack([z,fixed,free])


def predict(name,j):
    _,scale,freq=scaling(packets(name,j,'train'))
    base,sd=scale[1]
    src=read(pack(name,j)/'0.npz')
    r=src['y'][list(src['method']).index('pca_rbf'),:,1,:128].astype(float)
    dest=TARGET/name/str(j)
    dest.mkdir(parents=True,exist_ok=True)
    H=np.random.default_rng(1441).normal(size=(12,12))/20+np.diag(np.linspace(.5,2,12))
    for s in SEEDS:
        f=read(packdir(name,j,'blind')/f'{s}.npz')
        path=checkpoint(name,j,s,'Ta')
        rec=json.loads((path.parent.parent/'receipt.json').read_text())
        assert any(v['seed']==s and v['mode']=='Ta' and sha(path)==v['sha256'] for v in rec)
        w=read(path)
        A=w['rna.1.weight']*sd[:,None]
        b=w['rna.1.bias']*sd+base
        W=w['readout.weight'].astype(float)
        c=w['readout.bias'].astype(float)
        z=f['Ta_v'].astype(float)
        pos=list(f['names']).index('Ta')
        q=z@A.T+b
        np.testing.assert_allclose(q,f['y'][pos,:,1],rtol=0,atol=2.e-6)
        for key,ref in [('mean',np.broadcast_to(base[:128],r.shape)),('pca',r)]:
            e=ref-q[:,:128]
            y=moves(z,A[:128],W,e)
            alt=moves(z@np.linalg.inv(H).T,(A@H)[:128],W@H,e)@H.T
            np.testing.assert_allclose(y,alt,atol=1.e-10,rtol=1.e-11)
            p=.75*softmax(y@W.T+c,axis=-1)+.25*freq
            np.testing.assert_allclose(p[0],f['p'][pos],rtol=0,atol=2.e-7)
            assert abs(p[1]-p[0]).max()<1.e-12
            np.savez_compressed(dest/f'{s}_{key}.npz',y=y@A.T+b,p=p,ref=ref)


def score(name):
    records=json.loads((TARGET/name/'seal.json').read_text())
    assert len(records)==2*len(SEEDS)*FOLDS[name]
    assert all(sha(k)==v for k,v in records.items())
    rows=[]
    for j in range(FOLDS[name]):
        d=packets(name,j,'score')
        i=d['n'][:,1]>0
        for s in SEEDS:
            for k in ('mean','pca'):
                file=read(TARGET/name/str(j)/f'{s}_{k}.npz')
                y,p,r=file['y'][:,i],file['p'],file['ref'][i]
                actual=d['y'][i,1].astype(float)
                loss=(y-actual)**2
                mse=loss[:,:,:128].mean(-1)
                a=np.concatenate([y[:,:,:128],r[None]])
                u=np.diff(a,axis=0)
                g=((2*(actual[:,:128]-a[0])-u)*u).mean(-1)
                gaps=np.diff(((a-actual[:,:128])**2).mean(-1),axis=0)
                err=abs(g+gaps).max()
                assert err<1.e-12
                for t,label in enumerate(('native','fixed','free')):
                    row=dict(fold=j,seed=s,target=k,state=label,n=int(i.sum()),
                             mse=mse[t].mean(),other=loss[t,:,128:].mean(),
                             gain_to_next=g[t].mean(),identity=err,max_p=abs(p[t]-p[0]).max())
                    for assay in ('counts','atac'):
                        if assay not in d:
                            continue
                        counts=d[assay]
                        n=counts.sum(1)
                        keep=n>0
                        row['n_'+assay]=keep.sum()
                        row['ce_'+assay]=-((counts[keep]*np.log(p[t,keep])).sum(1)/n[keep]).mean()
                    rows.append(row)
    df=pd.DataFrame(rows)
    save(df,'heads',name+'_folds')
    summary=[]
    for (k,t),v in df.groupby(['target','state']):
        row=dict(target=k,state=t)
        for col in ('mse','other','gain_to_next','ce_counts','ce_atac'):
            if col in v:
                weight='n_atac' if col=='ce_atac' else 'n'
                row[col]=np.average(v[col],weights=v[weight])
        for col in ('max_p','identity'):
            row[col]=v[col].max()
        summary.append(row)
    save(summary,'heads',name+'_summary')


if __name__=='__main__':
    name,stage=sys.argv[1:]
    if stage=='predict':
        verify(name,'blind')
        locked=json.loads((ROOT/name/'readout'/'seal.json').read_text())
        assert all(sha(k)==v for k,v in locked.items())
        for j in range(FOLDS[name]):
            predict(name,j)
        write(TARGET/name/'seal.json',{str(f):sha(f) for f in sorted((TARGET/name).glob('*/*.npz'))})
    else:
        assert stage=='score'
        score(name)
