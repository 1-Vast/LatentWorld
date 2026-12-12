"""Contrast only different components in one held fold. No fit and no action labels."""
import json
import sys
from itertools import permutations

import numpy as np
import pandas as pd

from direction_fit import FOLDS,SEEDS,ROOT,checkpoint,packets,scaling,sha,write
from direction_predict import packdir,verify
from direction_readout import baselines,pack
from direction_score import read
from direction_specific import subspace
from direction_summary import save
from sibling_cells import moments


def matrices(i,peer,y,cov):
    a=y[i]-y[peer]
    V=a.T@a/len(peer)
    return V,V-cov[i]-cov[peer].mean(0)


def gain(i,peer,y,h):
    a=y[i]-y[peer]
    b=h[:,i,None,:]-h[:,peer,:]
    g=((2*a-b)*b).sum(-1)
    np.testing.assert_allclose(g,(a*a).sum(-1)-((a-b)**2).sum(-1),atol=1.e-11)
    return g.mean()


def check():
    rng=np.random.default_rng(731)
    x,y=[rng.normal(size=(n,8)) for n in (3,4)]
    m=np.stack([x.mean(0),y.mean(0)])
    c=np.stack([np.cov(a.T)/len(a) for a in (x,y)])
    V,U=matrices(0,[1],m,c)
    h=rng.normal(size=(1,2,8))
    direct=np.mean([np.outer(x[r]-y[a],x[s]-y[b]) for r,s in permutations(range(3),2)
                    for a,b in permutations(range(4),2)],axis=0)
    np.testing.assert_allclose(U,direct,atol=1.e-12)
    for v,w in zip((V,U),matrices(0,[1],m+2,c)):
        np.testing.assert_allclose(v,w,atol=1.e-12)
    assert abs(gain(0,[1],m,h)-gain(0,[1],m+1,h+2))<1.e-12
    return float(abs(direct-U).max())


def local(bank,q,zt,pca,random):
    d=((bank-q)**2).sum(1)
    near=np.argsort(d,kind='stable')[:16]
    weights=np.exp(-d[near]/max(d[near[-1]],1.e-14))
    weights/=weights.sum()
    def center(a):
        return np.sqrt(weights[:,None])*(a[near]-weights@a[near])
    raw=center(bank)
    for k,values in [('raw',[None]),('pca',[raw@pca]),('random',[raw@random]),('Ta',map(center,zt))]:
        yield 'local_'+k,np.stack([subspace(raw,z).T for z in values])


def frozen(name,j,tr):
    pca,random=baselines(tr)
    _,ys,_=scaling(tr)
    heads,zt,forecasts=[],[],{}
    for s in (0,*SEEDS):
        t=read(packdir(name,j,'blind')/(f'{s}.npz' if s else 'fixed.npz'))
        h=read(pack(name,j)/f'{s}.npz')
        for file,field,keys in [(t,'names',('mean','rbf','Ta','Da','T','Tswap','Ta_clear','D','D0')),
                                (h,'method',('pca_rbf','Ta_z_rbf','Ta_u_rbf','Ta_v_rbf'))]:
            for k,y in zip(file[field],file['y']):
                if k in keys:
                    forecasts.setdefault(k,[]).append(y[:,:,:128].astype(float))
        if s:
            zt.append(t['Ta_train'].astype(float))
            path=checkpoint(name,j,s,'Ta')
            receipt=json.loads((path.parent.parent/'receipt.json').read_text())
            assert any(r['seed']==s and r['mode']=='Ta' and r['sha256']==sha(path) for r in receipt)
            weights=read(path)
            blocks=[]
            for b in range(2):
                A=weights[f'rna.{b}.weight'][:128]*ys[b,1,:128,None]
                assert np.linalg.matrix_rank(A)==12
                blocks.append(np.linalg.qr(A)[0])
            heads.append(blocks)
    assert len(forecasts)==13
    return pca,random,zt,np.array(heads),{k:np.stack(v) for k,v in forecasts.items()}


def diagnostics(name,j):
    tr,q,d,g=[packets(name,j,k) for k in ('train','query','score','genes')]
    pca,random,z,head,forecasts=frozen(name,j,tr)
    bank=tr['x'].astype(float)
    for t,idx,y,cov in moments(name,d,g['genes'][:128]):
        comp=d['component'][idx]
        h={k:a[:,idx,t] for k,a in forecasts.items() if t or k not in ('Ta_v_rbf','D0')}
        for i,r in enumerate(idx):
            bases=dict(pca=pca[None],random=random[None],head_Ta=head[:,t])
            bases.update(local(bank,q['x'][r],z,pca,random))
            for subset,mask in [('all',np.ones(len(idx),bool)),('omit_largest',~d['largest'][idx])]:
                peer=np.flatnonzero(mask & (comp!=comp[i]))
                if not mask[i] or not len(peer):
                    continue
                V,U=matrices(i,peer,y,cov)
                v=dict(V=V.trace(),U=U.trace())
                for k,B in bases.items():
                    assert np.isfinite(B).all()
                    v['V_'+k]=((V@B)*B).sum((1,2)).mean()
                    v['U_'+k]=((U@B)*B).sum((1,2)).mean()
                for k,a in h.items():
                    v['gain_'+k]=gain(i,peer,y,a)
                assert v['gain_mean']==0 and v['gain_Ta']<=v['V_head_Ta']+1.e-5
                yield dict(fold=j,time=('mid','end')[t],subset=subset,n_components=comp[i],
                           **{k:value/256 for k,value in v.items()})


def main(name):
    verify(name,'blind')
    f=ROOT/name/'readout'/'seal.json'
    assert all(sha(k)==v for k,v in json.loads(f.read_text()).items())
    delta=check()
    df=pd.DataFrame(r for j in range(FOLDS[name]) for r in diagnostics(name,j))
    rows=[]
    for fold in ['all',*range(FOLDS[name])]:
        subset=df if fold=='all' else df[df.fold==fold]
        for (t,m),g in subset.groupby(['time','subset']):
            values=g.drop(columns=['fold','time','subset','n_components']).mean()
            rows.append(dict(fold=fold,time=t,subset=m,origins=len(g),components=g.n_components.nunique(),
                             **values.to_dict()))
    verify(name,'blind')
    save(rows,'siblings',name)
    write(f'evidence/siblings_{name}.json',dict(distinct_pair_identity=delta,frozen=True,
          blind=sha(ROOT/name/'blind.json'),readout=sha(f),counts_and_means_match=True,rows=len(rows)))


if __name__=='__main__':
    main(sys.argv[1])
