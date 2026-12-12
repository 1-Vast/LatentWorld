"""Blind inference, frozen-head checks and an independent observed-cut tier."""
import json
import sys

import numpy as np
import torch

import biddy_state
from direction_fit import (FOLDS,MODES,ROOT,SEEDS,TIMES,advance,checkpoint,molecular,
                           packets,prior,restore,scaling,sha,tensor,write)
from direction_baselines import predict,probe


def readout(net,xstate,ys,p,shrink=.25):
    z,u,v=xstate
    y=molecular(net,u,v).double().numpy()*ys[:,1]+ys[:,0]
    probs=net.readout(v).double().softmax(-1).numpy()
    return dict(y=y,p=(1-shrink)*probs+shrink*p)


def project(net,train_v,v):
    """Replace exactly the directions invisible to the softmax by training means."""
    W=net.readout.weight.numpy().astype(float)
    centered=W-W.mean(0)
    _,s,vh=np.linalg.svd(centered,full_matrices=False)
    B=vh[s>s[0]*1.e-8]
    assert len(B)==2
    a=train_v.numpy().astype(float).mean(0)
    old=v.numpy().astype(float)
    new=a+((old-a)@B.T)@B
    err=np.max(np.abs((new-old)@centered.T))
    assert err<1.e-10
    return new,B,err


def fixed(data,q):
    out=predict(data,q)
    x=data['x'].astype(float)
    mean=x.mean(0)
    basis=np.linalg.svd(x-mean,full_matrices=False)[2][:12].T
    out['pca']=probe(data,(x-mean)@basis,(q['x']-mean)@basis)
    out['raw']=probe(data,x,q['x'])
    return out


def write_fold(root,methods,extra):
    root.parent.mkdir(parents=True,exist_ok=True)
    for name,d in methods.items():
        assert set(d)=={'p','y'} and d['p'].shape==(len(d['y']),3)
        np.testing.assert_allclose(d['p'].sum(1),1.,atol=1.e-12,rtol=0.)
        assert np.isfinite(d['y']).all() and (d['p']>0).all()
    np.savez_compressed(root,names=list(methods),p=np.stack([d['p'] for d in methods.values()]),
                        y=np.stack([d['y'] for d in methods.values()]).astype('f'),**extra)


def packdir(name,j,tier):
    return ROOT/name/tier/str(j)


@torch.no_grad()
def legacy(j):
    tr=packets('biddy',j,'train','legacy')
    q=packets('biddy',j,'query','legacy')
    net,m,s,cfg=biddy_state.restore(j)
    m,s=m.numpy(),s.numpy()
    np.testing.assert_allclose(m,tr['x'].mean(0),atol=5.e-6,rtol=1.e-5)
    np.testing.assert_allclose(s,tr['x'].std(0).clip(.1),atol=5.e-6,rtol=1.e-5)
    y=prior(tr['counts'])
    a,b=[tensor((r['x']-m)/s) for r in (tr,q)]
    out=fixed(tr,q)
    extra={}
    for mode in ('direct','roll','static','reset'):
        train,test=[biddy_state.states(net,x,mode) for x in (a,b)]
        v,w=train['z28'],test['z28']
        p=net.readout(w).double().softmax(-1).numpy()
        out[mode]=dict(y=probe(tr,v.numpy(),w.numpy())['y'],p=(1-cfg['shrink'])*p+cfg['shrink']*y)
        extra[mode]=w.numpy()
        if mode=='direct':
            extra.update(ztrain=train['z0'].numpy(),ztest=test['z0'].numpy())
            _,B,err=project(net,v,w)
            out['onlyP']=probe(tr,v.numpy()@B.T,w.numpy()@B.T)
            out['onlyP']['p']=out[mode]['p']
            extra['null_err']=err
    write_fold(packdir('biddy',j,'legacy')/'archive.npz',out,extra)


def donor_sets(x,name):
    n=len(x)
    x=x.astype(float)
    d2=(x*x).sum(1)
    d=d2[:,None]+d2-2*x@x.T
    np.fill_diagonal(d,np.inf)
    k=13 if name=='biddy' else 1
    near=np.argsort(d,axis=1,kind='stable')[:,:k].T
    rng=np.random.default_rng(171)
    order=rng.permutation(n)
    other=np.empty(n,int)
    other[order]=np.roll(order,1)
    assert (other!=np.arange(n)).all()
    return near,other


@torch.no_grad()
def blind(name,j):
    tr,q=[packets(name,j,k) for k in ('train','query')]
    xs,ys,p=scaling(tr)
    a,b=[tensor((r['x']-xs[0])/xs[1]) for r in (tr,q)]
    dest=packdir(name,j,'blind')
    near,other=donor_sets(q['x'],name)
    write_fold(dest/'fixed.npz',fixed(tr,q),dict(nearest=near,other=other))
    hours=TIMES[name]
    for seed in SEEDS:
        out,extra={},{}
        for mode in MODES:
            net=restore(name,j,seed,mode)
            V=advance(net,b,hours,mode[0])
            out[mode]=readout(net,V,ys,p)
            if mode not in ('D','Da','T','Ta'):
                continue
            z,u,v=V
            Z,U,W=advance(net,a,hours,mode[0])
            extra.update({mode+'_z':z.numpy(),mode+'_u':u.numpy(),mode+'_v':v.numpy(),
                          mode+'_train':Z.numpy()})
            if mode[0]!='T':
                continue
            changes={'clear':torch.zeros_like(z),'mean':(U-Z).mean(0,keepdim=True).expand_as(z),
                     'random':(u-z)[other]}
            changes.update({'near'+str(k):(u-z)[idx] for k,idx in enumerate(near)})
            for k,d in changes.items():
                _,_,end=advance(net,b,hours,'T',change=d)
                out[mode+'_'+k]=readout(net,(z,u,end),ys,p)
            new,B,err=project(net,W,v)
            layer=net.rna[1]
            read=new@layer.weight.numpy().T+layer.bias.numpy()
            alt=out[mode]['y'].copy()
            alt[:,1]=read*ys[1,1]+ys[1,0]
            out[mode+'_null']=dict(y=alt,p=out[mode]['p'])
            extra[mode+'_null_err']=err
            extra[mode+'_new']=new
            out[mode+'_probe']=probe(tr,W.numpy(),v.numpy())
            out[mode+'_onlyP']=probe(tr,W.numpy()@B.T,v.numpy()@B.T)
            out[mode+'_zprobe']=probe(tr,Z.numpy(),z.numpy())
        for key,d,t in (('F','D','T'),('Fa','Da','Ta')):
            out[key]={k:.5*(out[d][k]+out[t][k]) for k in ('y','p')}
        write_fold(dest/f'{seed}.npz',out,extra)
        print(name,j,seed,'blind',flush=True)


def seal(name,tier):
    folders=[tier]
    if tier=='blind' and name=='biddy':
        folders.append('legacy')
    files={str(p):sha(p) for d in folders for p in sorted((ROOT/name/d).rglob('*.npz'))}
    assert len(files)==FOLDS[name]*(1+len(SEEDS)+(len(folders)-1))
    write(ROOT/name/(tier+'.json'),files)


def verify(name,tier):
    for path,h in json.loads((ROOT/name/(tier+'.json')).read_text()).items():
        assert sha(path)==h


@torch.no_grad()
def seen(name,j):
    tr=packets(name,j,'train')
    q=packets(name,j,'query')
    obs=packets(name,j,'observe')
    idx=np.flatnonzero(obs['available'])
    mask=tr['n'][:,0]>0
    matched={k:v[mask] for k,v in tr.items()}
    matched['x']=matched['y'][:,0,:128]
    visible=dict(x=obs['y'][idx])
    dest=packdir(name,j,'seen')
    write_fold(dest/'fixed.npz',fixed(matched,visible),dict(idx=idx))
    xs,ys,p=scaling(tr)
    b,o=[tensor((v-xs[0])/xs[1]) for v in (q['x'][idx],visible['x'])]
    for seed in SEEDS:
        out={}
        for mode in ('T','Ta','D','Da'):
            net=restore(name,j,seed,mode)
            V=advance(net,b,TIMES[name],'T',observed=o)
            out[mode]=readout(net,V,ys,p)
        write_fold(dest/f'{seed}.npz',out,{})


if __name__=='__main__':
    name,tier=sys.argv[1:]
    if tier=='blind':
        for j in range(FOLDS[name]):
            if name=='biddy':
                legacy(j)
            blind(name,j)
    else:
        assert tier=='seen'
        verify(name,'blind')
        for j in range(FOLDS[name]):
            seen(name,j)
    seal(name,tier)
