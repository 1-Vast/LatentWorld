"""Blind deployment with separate restart and observed outcomes. No oracle fields in Blind."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch

from sources import write
from ustat_data import SEEDS,archived,nuclei
from ustat_encode import Frozen
from ustat_fit import setup,batch,decoded,load_fit,folder,regimes
from ustat_model import query
from ustat_baselines import forecast
import ustat_fast as fast
import ustat_state as op

STUDY=Path('studies/udistinct')


@dataclass
class Blind:
    origin: torch.Tensor
    u: object
    v: object


def initial(encoder,bags,schedule):
    state=encoder.moments(bags)
    mean=np.stack([v.mean(0,dtype=float) for v in bags])
    plan=torch.tensor(schedule)
    return Blind(torch.tensor(mean),query(state,plan),query(state,plan,True))


def read_start(obs):
    row=obs.start[:,:,0].flatten(0,1)
    return fast.Cut(row[:,:4],row[:,4:].view(-1,4,4))


def pair_change(rows,mean):
    return fast.Cut(*(x-y for x,y in zip(rows,mean)))


def take(cut,idx):
    return fast.Cut(*(v.view(len(idx),-1,*v.shape[1:])[idx].flatten(0,1) for v in cut))


def average(cut,d,n):
    return fast.Cut(*(v.view(-1,d,*v.shape[1:]).mean(0,keepdim=True)
                      .expand(n,d,*v.shape[1:]).flatten(0,1) for v in cut))


def peers(d,ids):
    """Different unit, identical clocks and actions if possible. Keep unsupported rows masked."""
    order=np.arange(len(ids))
    for i,j in enumerate(ids):
        for k in np.roll(np.arange(len(ids)),-i-1):
            l=ids[k]
            if d.unit[j]==d.unit[l]:
                continue
            if d.name=='Sanger' and (d.origin[j]%2!=d.origin[l]%2 or d.block[j]!=d.block[l]):
                continue
            if d.name=='B':
                if not np.array_equal(d.schedule[j,:,:9],d.schedule[l,:,:9]):
                    continue
            elif not np.array_equal(d.schedule[j],d.schedule[l]):
                continue
            order[i]=k
            break
    return order


@torch.no_grad()
def blind(code,obs,training,model,idx):
    """The current state is committed without access to a future assay."""
    selected=obs.v if model.mode=='plugin' else obs.u
    out=model(selected)
    pred=decoded(out,code).double().numpy()
    if model.mode not in ('shared','plugin') or out.end is None:
        return pred,{},{}
    diagnostics={}
    other=obs.u if model.mode=='plugin' else obs.v
    cross=decoded(model(other),code).double().numpy()
    if model.mode=='plugin':
        return pred,{'Vtrained_U':cross},diagnostics
    alt={'Utrained_V':cross}
    k=model.d
    start=read_start(selected)
    change=pair_change(out.first,start)
    traincut=model.start(training.u)
    common=average(traincut,k,len(idx))
    common_delta=average(pair_change(traincut,read_start(training.u)),k,len(idx))
    negative={}
    def store(name,cut,mask=False):
        endpoint=model.finish(selected,cut)
        pairs=torch.stack([code.decode(cut.u1),code.decode(endpoint)],1).double().numpy()
        if mask:
            pairs[idx==np.arange(len(idx))]=np.nan
        alt[name]=pairs
        if name.endswith('change'):
            negative[name]=float((cut.u1< -1e-6).any(1).float().mean())
    store('bypass',start)
    store('common',common)
    store('swapped',take(out.first,idx),True)
    for name,delta in [('common_change',common_delta),('swapped_change',take(change,idx))]:
        store(name,fast.Cut(*(a+b for a,b in zip(start,delta))),name.startswith('swapped'))
    diagnostics['negative_axes']=negative
    diagnostics['swap_count']=int((idx!=np.arange(len(idx))).sum())
    diagnostics['change_rms']=float(change.u1.square().mean().sqrt())
    # Degree-four compilation is evaluated only for the held prediction.
    first,second=selected.schedule.unbind(1)
    a,b=model.logits(first),model.logits(second)
    weights=op.compose(a,b,model.mix)
    exact=torch.bmm(selected.degree4.reshape(-1,1,35),weights)[:,0]
    difference=float((exact-out.end).abs().max())
    assert difference<2.e-6,difference
    diagnostics['compiler_max']=difference
    diagnostics['origin_error']=float((code.decode(start.u1)-obs.origin).square().mean().sqrt())
    for tag,table,prob in [('first',a,start.u1),('second',b,out.first.u1)]:
        rows=table.softmax(-1)
        i,j=torch.triu_indices(4,4)
        delta=rows-(rows[:,[0,4,7,9]][:,i]+rows[:,[0,4,7,9]][:,j])/2
        diagnostics[tag+'_mixed_TV']=float(.5*delta[:,i!=j].abs().sum(-1).mean())
        diagnostics[tag+'_root_entropy']=float(-(prob*prob.clamp_min(1e-15).log()).sum(1).mean())
        diagnostics[tag+'_response_span']=float(.5*torch.cdist(rows,rows,p=1).amax((1,2)).mean())
    return pred,alt,diagnostics


@torch.no_grad()
def observed_restart(encoder,model,mid,obs):
    moments=encoder.moments(mid,False)
    cut=fast.Cut(*(v.flatten(0,1).float() for v in moments))
    return encoder.code.decode(model.finish(obs.u,cut)).double().numpy()


def observed(d,ids):
    return np.stack([[rows[i].mean(0,dtype=float) for i in ids] for rows in d.bags[1:]],1)


def evaluate(place,encoder,d,training,models,extra=None):
    """Separate labels stay inaccessible to all blind predictions and direct controls."""
    place.parent.mkdir(parents=True,exist_ok=True)
    ids=np.flatnonzero(d.split=='test')
    i=peers(d,ids)
    obs=initial(encoder,[d.bags[0][j] for j in ids],d.schedule[ids])
    predictions,selected=forecast(*training,obs)
    notes={}
    for mode,model in models.items():
        p,other,record=blind(encoder.code,obs,training[0],model,i)
        predictions[mode]=p
        predictions.update(other)
        if record:
            notes[mode]=record
    if extra:
        for label,model in extra.items():
            predictions[label]=decoded(model(obs.u),encoder.code).detach().double().numpy()
    if not all(np.isfinite(x).all() for k,x in predictions.items() if not k.startswith('swapped')):
        raise ValueError('nonfinite prediction')
    # All blind outputs are closed before evaluating a restart.
    if len(d.bags)==3:
        restart=observed_restart(encoder,models['shared'],[d.bags[1][j] for j in ids],obs)
        predictions['restart']=np.stack((predictions['shared'][:,0],restart),1)
    target=observed(d,ids)
    assert all(v.shape==target.shape for v in predictions.values())
    np.savez_compressed(place.with_suffix('.npz'),target=target,unit=d.unit[ids],block=d.block[ids],
                        row=d.origin[ids],peer=i,**predictions)
    write(place.with_suffix('.json'),dict(tuning=selected,diagnostics=notes))


def production(name,seeds):
    encoder=Frozen(name)
    tables={key:archived(key) for key in 'NAB'}
    tables['GSE']=nuclei()
    banks={k:[batch(encoder,tables[k],r) for r in ('train','val')] for k in 'NAB'}
    for seed in seeds:
        for factor,modes in regimes(name):
            out=STUDY/name/str(factor)/str(seed)
            def fitted(k,mode):
                return load_fit(folder(name,factor,seed,mode),k,mode,encoder)
            stages={k:{m:fitted(k,m) for m in modes} for k in 'NAB'}
            for key,data in tables.items():
                stage='N' if key=='GSE' else key
                extra={}
                if key in ('N','A'):
                    extra['after_B']=stages['B']['shared']
                if key=='B':
                    extra['before_B']=stages['A']['shared']
                evaluate(out/key,encoder,data,banks[stage],stages[stage],extra)
            print('closed',name,seed,factor,flush=True)


if __name__=='__main__':
    setup()
    for arg in sys.argv[1:]:
        if arg in ('rna','release'):
            production(arg,SEEDS)
        else:
            assert arg in ('small','atlas')
            for s in SEEDS:
                production(f'{arg}_{s}',[s])
