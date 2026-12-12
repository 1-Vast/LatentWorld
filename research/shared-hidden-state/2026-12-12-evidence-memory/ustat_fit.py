"""Paired optimizer budgets. No test rows in training, validation or checkpoint selection."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np
import torch

from sources import sha,write
from ustat_data import archived,SEEDS
from ustat_encode import Frozen
from ustat_model import Rule,MODES,query


ROOT=Path('ustat_fits')
BUDGET={'N':(120,8,6,.004),'A':(72,8,3,.004),'B':(24,3,3,.002),'S':(120,8,6,.004)}


@dataclass
class Batch:
    u: object
    v: object
    unit: np.ndarray
    rna: torch.Tensor
    root: torch.Tensor
    pair: torch.Tensor
    origin: torch.Tensor


def batch(encoder,d,role):
    keep=np.flatnonzero(d.split==role)
    x=[[rows[i] for i in keep] for rows in d.bags]
    source=encoder.moments(x[0])
    schedule=torch.tensor(d.schedule[keep])
    encoded=[encoder.moments(b,False) for b in x[1:]]
    rna=np.stack([[y.mean(0,dtype=float) for y in t] for t in x],1)
    if encoder.code.name=='rna':
        np.testing.assert_allclose(encoder.code.decode(source.u1),rna[:,0],atol=2e-7)
    return Batch(query(source,schedule),query(source,schedule,True),
                 d.unit[keep],torch.tensor(rna[:,1:]).float(),torch.stack([m[0] for m in encoded],1).float(),
                 encoded[0][1].float(),torch.tensor(rna[:,0]).float())


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def decoded(out,code):
    roots=[out.first.u1]
    if out.end is not None:
        roots.append(out.end)
    return torch.stack([code.decode(r) for r in roots],1)


def macro(x,unit):
    return np.mean([x[unit==k].mean() for k in np.unique(unit)]).item()


@torch.no_grad()
def validate(model,code,d):
    obs=d.v if model.mode=='plugin' else d.u
    pred=decoded(model(obs),code)
    return macro((pred.double()-d.rna).square().mean(2).sqrt().numpy(),d.unit)


def loss(model,code,d,i):
    inputs=d.v if model.mode=='plugin' else d.u
    out=model(inputs.select(i))
    err=(decoded(out,code)-d.rna[i]).square().mean()
    roots=[out.first.u1]
    if out.end is not None:
        roots.append(out.end)
    p=torch.stack([r.view(len(i),model.d,4) for r in roots],1)
    err=err+.25*(p-d.root[i]).square().sum(-1).mean()
    if out.end is not None:
        err=err+.125*(out.first.u2.view(len(i),model.d,4,4)-d.pair[i]).square().sum((2,3)).mean()
    return err


def train(model,code,panels,seed,key,factor):
    trainset,val=panels
    base,n,checks,lr=BUDGET[key]
    total=base*factor
    rng=np.random.default_rng(seed+ord(key))
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    trace=[dict(step=0,val=validate(model,code,val))]
    best=deepcopy(model.state_dict())
    at=0
    updates=[]
    for step in range(1,total+1):
        i=rng.choice(len(trainset.unit),n,replace=False)
        optimizer.zero_grad(set_to_none=True)
        v=loss(model,code,trainset,i)
        v.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        updates.append((v.item(),norm.item()))
        optimizer.step()
        if step%(total//checks)==0:
            score=validate(model,code,val)
            trace.append(dict(step=step,val=score))
            if score<trace[at]['val']:
                at=len(trace)-1
                best=deepcopy(model.state_dict())
    model.load_state_dict(best)
    return dict(selected=trace[at]['step'],trace=trace,loss=updates,
                batch=n,lr=lr,steps=total,parameters=sum(p.numel() for p in model.parameters()))


def fresh(code,mode,seed):
    torch.manual_seed(seed)
    return Rule(code.prior,mode)


def folder(name,factor,seed,mode):
    return ROOT/name/str(factor)/str(seed)/mode


def save_fit(place,key,model,history,code):
    place.mkdir(parents=True,exist_ok=True)
    file=place/(key+'.pt')
    torch.save(dict(weights=model.state_dict(),code=code,history=history),file)
    return dict(selected=history['selected'],trace=history['trace'],hash=sha(file),
                steps=history['steps'],batch=history['batch'],parameters=history['parameters'])


def load_fit(place,key,mode,encoder):
    state=torch.load(place/(key+'.pt'),map_location='cpu',weights_only=False)
    code=encoder.code
    assert state['code'].parent==code.parent
    for field in ('knots','prior','decoder','bias'):
        torch.testing.assert_close(getattr(code,field),getattr(state['code'],field),atol=0,rtol=0)
    model=Rule(code.prior,mode)
    model.load_state_dict(state['weights'])
    return model.eval()


def regimes(name):
    if name=='rna':
        return [(4,MODES),(1,('shared','direct','suffix','plugin','unary'))]
    return [(4,('shared','direct','plugin','unary'))]


def production(name,seeds):
    code=Frozen(name)
    banks={k:[batch(code,archived(k),r) for r in ('train','val')] for k in 'NAB'}
    for seed in seeds:
        summary=[]
        timers=[]
        for factor,modes in regimes(name):
            for mode in modes:
                place=folder(name,factor,seed,mode)
                model=fresh(code.code,mode,seed)
                for k in 'NAB':
                    if k=='A' and mode=='reset':
                        model=fresh(code.code,mode,seed)
                    started=time.perf_counter()
                    log=train(model,code.code,banks[k],seed,k,factor)
                    secs=time.perf_counter()-started
                    line=save_fit(place,k,model,log,code.code)
                    line.update(mode=mode,seed=seed,code=name,stage=k,budget=factor)
                    summary.append(line)
                    timers.append([factor,mode,k,secs])
                print(name,seed,factor,mode,round(sum(x[3] for x in timers[-3:]),3),flush=True)
        write(f'evidence/ufit_{name}_{seed}.json',summary)
        write(f'log/ufit_{name}_{seed}_times.json',timers)


if __name__=='__main__':
    setup()
    for arg in sys.argv[1:]:
        if arg in ('rna','release'):
            production(arg,SEEDS)
        else:
            assert arg in ('small','atlas')
            for s in SEEDS:
                production(f'{arg}_{s}',[s])
