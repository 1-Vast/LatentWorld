"""All fitting roles are day-excluded and do not contain the held timing."""
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

from placement_model import Model,SPECS,SEEDS,TAGS,balance,calendar,objective,setup
from sources import sha,write


DATA=Path('studies/position_input')
FITS=Path('position_fits')
BUDGET=320
EVERY=4


def read_role(name):
    p=DATA/(name+'.npz')
    assert sha(p)==json.loads(Path('evidence/position_inputs.json').read_text())['roles'][p.name]
    with np.load(p,allow_pickle=False) as z:
        return dict(z)


def inputs(tag,j):
    assert tag in TAGS
    raw=read_role('train'+str(j))
    assert set(raw)=={'values','arm','dose','day','boundary'}
    assert set(raw['day'])=={1,2,3}-{j} and set(raw['arm'])=={0,1,3}
    if tag=='boundary':
        raw['values']=raw['boundary']
    del raw['boundary']
    if tag in ('one_a','one_b'):
        keep=raw['day']==np.unique(raw['day'])[int(tag=='one_b')]
        raw={k:v[keep] for k,v in raw.items()}
    return raw


def standard(tr,dose):
    z=np.log(tr['dose'])
    return (np.log(dose)-z.mean())/z.std()


def tensors(tr):
    x=torch.as_tensor(tr['values'])
    c=calendar(standard(tr,tr['dose']),tr['arm'])
    wt=torch.as_tensor(balance(tr['day'],tr['dose'],tr['arm']))
    return x[:,:3],c,x[:,3:],wt


def fit(name,tr,iterations):
    # Apply the same settings to all five seeds. Parameter blocks are disjoint.
    x,c,y,wt=tensors(tr)
    net=Model(name)
    measured=net.rule.endswith('_obs')
    obs=y[:,:2] if measured else None
    omit=measured or net.rule=='omit'
    opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.01)
    weights={k:[] for k in ('W','v')}
    log=[]
    seconds=[]
    begin=time.process_time()
    for epoch in range(iterations):
        opt.zero_grad(set_to_none=True)
        pred=net(x,c,obs)
        loss=objective(pred,y,wt,omit)
        loss.backward()
        opt.step()
        if (epoch+1)%EVERY==0:
            seconds.append(time.process_time()-begin)
            log.append(float(loss.detach()))
            for k in weights:
                weights[k].append(getattr(net,k).detach().numpy().copy())
    saved={k:np.stack(v) for k,v in weights.items()}
    assert all(np.isfinite(v).all() for v in [saved['W'],saved['v'],np.asarray(log)])
    return saved,dict(width=net.W.shape[1],parameters=net.count,loss=log),seconds


def restore(path,name,steps=BUDGET):
    assert 0<steps<=BUDGET and steps%EVERY==0
    m=Model(name)
    with np.load(path/(name+'.npz')) as z:
        m.load_state_dict({k:torch.as_tensor(z[k][steps//EVERY-1]) for k in ('W','v')})
    return m.eval()


def train(tag,day):
    run=FITS/tag/str(day)
    run.mkdir(parents=True,exist_ok=False)
    tr=inputs(tag,day)
    learned={}
    clocks={}
    for name in SPECS:
        values,learned[name],clocks[name]=fit(name,tr,BUDGET)
        np.savez_compressed(run/(name+'.npz'),**values)
    write(run/'fits.json',dict(tag=tag,day=day,models=learned,seeds=SEEDS,n=len(tr['values']),
           support=sorted(map(int,np.unique(tr['day']))),steps=BUDGET))
    # Hardware-dependent results stay outside the prediction and checkpoint digest.
    write(f'log/position_{tag}_{day}_cpu.json',dict(clock=clocks,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    write(run/'done.json',{p.name:sha(p) for p in sorted(run.iterdir())})


def verify(tag,day):
    run=FITS/tag/str(day)
    for k,h in json.loads((run/'done.json').read_text()).items():
        assert sha(run/k)==h
    return run


def equal_budget():
    groups={k:(k,) for k in ['T','O','S','D','Sum','Dminus','Cal','cutfit']}
    groups.update(F=('O2','D2'),DD=('D2','D2b'))
    logs=[]
    for day in [1,2,3]:
        verify('main',day)
        logs.append(json.loads(Path(f'log/position_main_{day}_cpu.json').read_text()))
    clock={k:sum(np.array(log['clock'][m]) for log in logs for m in members) for k,members in groups.items()}
    limit=min(v[-1] for v in clock.values())
    result={}
    for level,amount in [('short',limit/2),('matched',limit)]:
        out={}
        for name,c in clock.items():
            assert np.all(np.diff(c)>0)
            count=int((c<=amount+1.e-12).sum())
            assert count>=1
            out[name]=dict(steps=count*EVERY,seconds=c[count-1],unused=amount-c[count-1])
        result[level]=out
    write('evidence/position_budget.json',dict(clock='CPU seconds, sum of held-day fits, five seeds together',
          full={k:v[-1] for k,v in clock.items()},max_rss_kib=max(v['peak_rss_kib'] for v in logs),
          ceiling=limit,limits=result))


if __name__=='__main__':
    setup()
    if sys.argv[1]=='budget':
        equal_budget()
    else:
        for tag in sys.argv[1:]:
            for day in [1,2,3]:
                train(tag,day)
                print('fitted',tag,day,flush=True)
