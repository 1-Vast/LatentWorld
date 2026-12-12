"""One sealed cut per held well and method, all interventions applied only after that cut."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from placement_fit import BUDGET,inputs,read_role,restore,standard,tensors,verify
from placement_law import forward
from placement_model import SEEDS,REST,SPECS,TAGS,calendar,controls,ridge,setup
from sources import sha,write


ROOT=Path('studies/position')
SWAPS=('swap_h','swap_vis','swap_all')


def plans(d):
    return [calendar(d,np.full(len(d),arm)) for arm in range(4)]


def close(p,v):
    error=float(np.max(abs(p-v)))
    assert error<2.e-10,error
    return error


def alternatives(o,h,op,donor,mean):
    if op=='clear':
        h=torch.zeros_like(h)
    if op=='typical':
        h=mean
    if op in ('swap_h','swap_all'):
        h=h[:,donor]
    if op=='swap_all':
        o=o[:,donor]
    if op=='swap_vis':
        base=o[:,:,:1]
        o=torch.cat((base,base+(o[:,:,1:]-base)[:,donor]),-1)
    return o,h


def roll(net,x,cs,saved=None,obs=None,op='base',donor=None,mean=None,reverse=False):
    if net.kind in ('Cal','D','Sum','R'):
        return torch.stack([net(x,c,obs) for c in cs],2)
    mid,o,h=saved if saved is not None else net.prefix(x,cs[0][:,:2])
    if obs is not None:
        mid=obs.expand(len(SEEDS),-1,-1)
        o=torch.cat((o[:,:,:1],mid),-1)
    o,h=alternatives(o,h,op,donor,mean)
    source=x.expand(len(SEEDS),-1,-1) if net.kind=='S' else None
    result={}
    for a in (reversed(range(len(cs))) if reverse else range(len(cs))):
        suffix=net.suffix(o,h,cs[a][:,2:],source)
        result[a]=torch.cat((mid,suffix),-1)
    return torch.stack([result[a] for a in range(len(cs))],2)


def reference(net,x,d,pred,case,obs=None,op='base',donor=None,mean=None):
    err=0.
    for k in range(len(SEEDS)):
        for j in range(4):
            ref=forward(net.kind,net.W[k].numpy(),net.v[k].numpy(),x.numpy(),d,np.full(len(x),j),
                        obs=None if obs is None else obs.numpy(),op=op,donor=donor,
                        mean=None if mean is None else mean[k].numpy())
            err=max(err,close(ref['y'],pred[k,:,j]))
            if case is not None and 'h' in ref:
                err=max(err,close(ref['h'],case[2][k].numpy()))
    return err


def offsets(x,dose):
    n=len(dose)
    assert np.array_equal(dose,np.repeat([1.,3.164,10.],7))
    a=np.arange(n)
    donors=[7*(a//7)+(a+i)%7 for i in range(1,7)]
    err=np.stack([np.sum((x-x[i])**2,axis=1) for i in donors])
    nearest=np.min(np.where(err==err.min(0),np.stack(donors),n),0)
    return donors,nearest


def train_mean(net,tr,dose):
    x,c,_,wt=tensors(tr)
    h=net.prefix(x,c[:,:2])[2]
    z=torch.as_tensor((dose[:,None]==tr['dose']).astype(float))*wt
    return torch.matmul(z/z.sum(1,keepdim=True),h)


def profile(net,x,cs):
    # One complete four-plan query. Direct heads can skip intermediate losses at deployment.
    def call():
        if net.kind in ('D','Cal'):
            return torch.stack([net.direct(x,c[:,-1:]) for c in cs],2)
        return roll(net,x,cs,op='clear' if net.rule=='clear' else 'base')
    call()
    t=time.process_time()
    for _ in range(40):
        call()
    return (time.process_time()-t)/40


@torch.no_grad()
def day_forecast(tag,day,query,obs,out,errors,times):
    path=verify(tag,day)
    tr=inputs(tag,day)
    sl=slice((day-1)*21,day*21)
    x=torch.as_tensor(query['x'][sl])
    dose=query['dose'][sl]
    d=standard(tr,dose)
    cs=plans(d)
    obs=None if obs is None else torch.as_tensor(obs[sl])
    models=['T',*REST] if obs is not None else [k for k in SPECS if k not in REST]
    preds={}
    def put(label,op='base',donor=None,mean=None):
        p=roll(net,x,cs,cut,obs,op,donor,mean).numpy()
        errors[label]=max(errors[label],reference(net,x,d,p,cut,obs,op,donor,mean))
        if label not in SWAPS:
            preds[label]=p
        return p
    for name in models:
        net=restore(path,name)
        cut=None
        if net.kind in ('T','S','O'):
            file=out/(str(day)+'_'+name+'_cut.npz')
            fresh=net.prefix(x,cs[0][:,:2])
            if obs is None or name!='T':
                np.savez_compressed(file,mid=fresh[0],visible=fresh[1],h=fresh[2],
                                    d=d,clock=np.array(22),model=sha(path/(name+'.npz')))
            with np.load(file) as state:
                assert str(state['model'])==sha(path/(name+'.npz')) and int(state['clock'])==22
                np.testing.assert_array_equal(state['d'],d)
                cut=tuple(torch.as_tensor(state[k]) for k in ('mid','visible','h'))
            for a,b in zip(cut,fresh):
                torch.testing.assert_close(a,b,atol=0.,rtol=0.)
        if obs is not None and name=='T':
            put('restart_keep')
            put('restart_clear','clear')
        else:
            op='clear' if net.rule in ('clear','clear_obs') else 'base'
            base=put(name,op)
            if obs is None:
                times[name]=profile(net,x,cs)
            if cut is not None:
                p=roll(net,x,cs,cut,obs,op,reverse=True)
                np.testing.assert_array_equal(base,p.numpy())
                for j,c in enumerate(cs):
                    errors['single_branch']=max(errors['single_branch'],close(base[:,:,j],net(x,c,obs).numpy()))
        if name=='T' and obs is None:
            put('clear','clear')
            put('typical','typical',mean=train_mean(net,tr,dose))
            donors,near=offsets(x.numpy(),dose)
            put('nearest_h','swap_h',near)
            for op in SWAPS:
                preds[op]=np.stack([put(op,op,other) for other in donors],2)
            for a,b in zip(cut,fresh):
                torch.testing.assert_close(a,b,atol=0.,rtol=0.)
    simple=controls(tr,x.numpy(),dose,None if obs is None else obs.numpy())
    if obs is None:
        preds['F']=(preds['D2']+preds.pop('O2'))*.5
        preds['DD']=(preds.pop('D2')+preds.pop('D2b'))*.5
        preds['half_T_clear']=(preds['T']+preds['clear'])*.5
        a,c,y,w=tensors(tr)
        simple['ridge']=np.stack([ridge(a.numpy(),c.numpy(),y.numpy(),w.numpy(),x.numpy(),k.numpy()) for k in cs],1)
    for k,v in simple.items():
        preds[k]=np.broadcast_to(v,(len(SEEDS),*v.shape))
    for k,p in preds.items():
        for stop,arm in ((2,1),(6,2),(8,3)):
            e=close(p[...,0,:stop],p[...,arm,:stop])
            errors['prefix']=max(errors['prefix'],e)
    return preds


def stage(tag,observed):
    out=ROOT/tag
    if not observed:
        out.mkdir(parents=True,exist_ok=False)
    q=read_role('query')
    assert set(q)=={'x','dose'}
    if observed:
        verify_seal(tag,'blind')
    extra=read_role('observe')['obs'] if observed else None
    errors=defaultdict(float)
    clocks={}
    all_days=[]
    for day in [1,2,3]:
        clocks[str(day)]={}
        all_days.append(day_forecast(tag,day,q,extra,out,errors,clocks[str(day)]))
    mode='observed' if observed else 'blind'
    file=out/(mode+'.npz')
    np.savez_compressed(file,**{k:np.concatenate([d[k] for d in all_days],axis=1) for k in sorted(all_days[0])})
    if not observed:
        write(f'log/position_{tag}_query.json',clocks)
    write(out/(mode+'.json'),dict(errors=errors,query=sha(file),observed=observed))
    write(out/(mode+'_seal.json'),{p.name:sha(p) for p in sorted(out.glob('*.npz'))})


def verify_seal(tag,mode):
    out=ROOT/tag
    for k,h in json.loads((out/(mode+'_seal.json')).read_text()).items():
        assert sha(out/k)==h


if __name__=='__main__':
    setup()
    assert sys.argv[1] in ('blind','observed')
    for tag in sys.argv[2:]:
        assert tag in TAGS
        stage(tag,sys.argv[1]=='observed')
