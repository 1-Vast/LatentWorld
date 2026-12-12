"""Independent readout-preserving interventions at a shared blind cut."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

import placement_fit as fit
from placement_forecast import ROOT,offsets,plans,verify_seal
from placement_model import SEEDS,setup
from placement_score import menu_metrics, reduce_menus, training_summary, write_table
from sources import sha,write


OUT=Path('studies/position_private')


def shrink(h,target):
    """Maximal line fraction from h toward target contained in [-1,1]^3."""
    delta=target-h
    gap=1-np.sign(delta)*h
    fraction=np.divide(gap,abs(delta),out=np.full_like(gap,np.inf),where=delta!=0.)
    return h+delta*np.clip(fraction.min(-1,keepdims=True),0.,1.)


def advance(o,h,c,W,v):
    h=np.tanh(np.concatenate((o,h,c),axis=-1)@W.T)
    return np.column_stack((o[:,1:],o[:,2]+h@v)),h


def origin(x,c,W,v):
    """Derivative of two predicted observations with respect to the first two inputs."""
    n=len(x)
    h=np.zeros_like(x)
    dh=np.zeros((n,3,2))
    o=x
    do=np.broadcast_to(np.eye(3,2),(n,3,2))
    for step in range(2):
        o,h=advance(o,h,c[:,step],W,v)
        dh=(1-h*h)[:,:,None]*(W[:,:3]@do+W[:,3:6]@dh)
        dy=do[:,2]+v@dh
        do=np.concatenate((do[:,1:],dy[:,None]),1)
    return o,h,do[:,1:]


def verify_reduced(x,cs,W,v,e,Q,cut,target):
    maxabs=0.
    for a,c in enumerate(cs):
        o,h=advance(x,np.zeros_like(x),c[:,0],W,v)
        q=h@Q
        ys=[o[:,-1]]
        for t in range(1,10):
            memory=np.outer((o[:,2]-o[:,1])/np.linalg.norm(v),e)+q@Q.T
            if t==2:
                maxabs=max(maxabs,np.abs(memory-cut).max())
            o,h=advance(o,memory,c[:,t],W,v)
            q=h@Q
            ys.append(o[:,-1])
        maxabs=max(maxabs,np.abs(np.stack(ys,-1)-target[:,a]).max())
    assert maxabs<1.e-9
    return maxabs


def suffix(o,h,cs,W,v):
    branches=[]
    for c in cs:
        y=list(o[:,1:].T)
        r,b=o,h
        for j in range(2,10):
            r,b=advance(r,b,c[:,j],W,v)
            y.append(r[:,2])
        branches.append(np.stack(y,-1))
    return np.stack(branches,1)


def candidates(h,e,donors):
    public=np.outer(h@e,e)
    private=h-public
    joint=h[donors]
    hp=joint-(joint@e)[...,None]*e
    restore=public[:,None,:]+hp
    yield 'erase_private',public
    yield 'erase_private_clip',shrink(h,public)
    yield 'erase_public',private
    yield 'mean_other_private',restore.mean(1)
    yield 'swap_private',restore
    yield 'swap_private_clip',shrink(h[:,None],restore)
    yield 'swap_public',private[:,None]+(joint@e)[...,None]*e


def blinded():
    verify_seal('main','blind')
    query=fit.read_role('query')
    with np.load(ROOT/'main/blind.npz') as z:
        native={k:z[k] for k in ('T','swap_vis','swap_all')}
    outputs=defaultdict(list)
    per_seed=[]
    movement=[]
    for d in (1,2,3):
        sl=slice((d-1)*21,d*21)
        x=query['x'][sl]
        levels=query['dose'][sl]
        train=fit.inputs('main',d)
        cs=[c.numpy() for c in plans(fit.standard(train,levels))]
        donors=np.stack(offsets(x,levels)[0],1)
        model=fit.restore(fit.verify('main',d),'T')
        with np.load(ROOT/'main'/f'{d}_T_cut.npz') as p:
            hidden,visible=p['h'],p['visible']
        current=defaultdict(list)
        for seed,(W,v) in enumerate(zip(model.W.detach().numpy(),model.v.detach().numpy())):
            n=np.linalg.norm(v)
            assert n>0
            e=v/n
            Q=np.linalg.svd(e[None],full_matrices=True)[2][1:].T
            o,h,J=origin(x,cs[0],W,v)
            sv=np.linalg.svd(J,compute_uv=False)
            err=np.abs(h@v-(o[:,2]-o[:,1])).max()
            diff=verify_reduced(x,cs,W,v,e,Q,h,native['T'][seed,sl])
            np.testing.assert_allclose(o,visible[seed],rtol=0,atol=1.e-12)
            np.testing.assert_allclose(h,hidden[seed],rtol=0,atol=1.e-12)
            assert err<1.e-12
            # A finite difference checks the two derivative columns numerically.
            fd=[]
            for j in (0,1):
                dx=np.eye(3)[j]*1.e-5
                fd.append((origin(x+dx,cs[0],W,v)[0][:,1:]-origin(x-dx,cs[0],W,v)[0][:,1:])/2.e-5)
            ferr=np.abs(np.stack(fd,2)-J).max()
            assert ferr<1.e-8
            cond=sv[:,0]/sv[:,1]
            ratio=np.linalg.norm(W[:,3:6]@Q)/np.linalg.norm(W[:,3:6])
            per_seed.append(dict(day=d,seed=SEEDS[seed],n=len(x),readout_norm=n,
               max_increment_error=err,max_reduced_error=diff,max_jacobian_error=ferr,
               min_sv=sv[:,1].min(),median_small_sv=np.median(sv[:,1]),max_sv=sv[:,0].max(),
               median_condition=np.median(cond),max_condition=cond.max(),private_weight_ratio=ratio))
            for name,z in candidates(h,e,donors):
                changed=z.ndim==3
                base=h[:,None] if changed else h
                residual=(z-base)@v
                outside=(np.abs(z)>1+1.e-12).any(-1)
                if 'private' in name:
                    assert np.max(abs(residual))<1.e-12
                if name.endswith('clip'):
                    assert not outside.any()
                movement.append(dict(day=d,seed=SEEDS[seed],method=name,n=outside.size,
                    out_of_cube=int(outside.sum()),max_readout_change=np.max(abs(residual)),
                    mean_displacement=np.linalg.norm(z-base,axis=-1).mean()))
                if changed:
                    y=np.stack([suffix(o,item,cs,W,v) for item in z.transpose(1,0,2)],1)
                else:
                    y=suffix(o,z,cs,W,v)
                current[name].append(y)
            for kind in ('swap_all','swap_vis'):
                p=native[kind][seed,sl].copy()
                cut=o[donors,2]
                if kind=='swap_vis':
                    cut=cut-o[donors,0]+o[:,0:1]
                p[:,:,:,1]=cut[:,:,None]
                current[kind+'_displaced'].append(p)
        for key,raw in current.items():
            outputs[key].append(np.stack(raw,0))
    OUT.mkdir()
    out=OUT/'pred.npz'
    np.savez_compressed(out,**{k:np.concatenate(v,1) for k,v in outputs.items()})
    write(OUT/'sealed.json',dict(sha256=sha(out),source=sha(ROOT/'main/blind.npz')))
    write_table(Path('evidence/position_private_map.csv'),per_seed)
    write_table(Path('evidence/position_private_movement.csv'),movement)


def evaluate():
    meta=json.loads((OUT/'sealed.json').read_text())
    assert meta['sha256']==sha(OUT/'pred.npz') and meta['source']==sha(ROOT/'main/blind.npz')
    data=fit.read_role('score')
    rows=[]
    menus={(j,d):np.where((data['day']==j)&(data['dose']==d))[0]
           for j in range(1,4) for d in (1.,3.164,10.)}
    with np.load(OUT/'pred.npz') as z:
        for name in z.files:
            p=z[name].mean(0)
            for (day,d),ix in menus.items():
                ref,_,weak=training_summary(data,menus,day,'main')
                donors=p[ix] if p.ndim==4 else None
                forecast=p[ix] if donors is None else donors.mean(1)
                y=data['values'][ix,3:]
                result=menu_metrics(y,data['arm'][ix],forecast,ref[(1.,3.164,10.).index(d)],weak,
                                    middle=not name.endswith('_displaced'),swapped=donors)
                rows.append(dict(method=name,day=day,dose=d,**result))
    write_table(OUT/'scores.csv',rows)
    for label,keys in [('scores',('method',)),('daily',('method','day'))]:
        write_table(Path('evidence/position_private_'+label+'.csv'),reduce_menus(rows,keys))


if __name__=='__main__':
    setup()
    {'blind':blinded,'score':evaluate}[sys.argv[1]]()
