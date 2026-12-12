"""Decouple resource-matched forecasts, blinded checks and scoring of the prescribed models."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import os

import numpy as np
import torch

import placement_fit as fits
import placement_forecast as forecast
import placement_law
import placement_layout
import placement_score as score
from placement_model import SEEDS,SPECS,TAGS,Model,calendar,setup
from sources import sha,write


@torch.no_grad()
def cost():
    rules=json.loads(Path('evidence/position_budget.json').read_text())
    q=fits.read_role('query')
    for key,budgets in rules['limits'].items():
        out=defaultdict(list)
        for day in [1,2,3]:
            path=fits.verify('main',day)
            tr=fits.inputs('main',day)
            sl=slice((day-1)*21,day*21)
            x=torch.as_tensor(q['x'][sl])
            cs=forecast.plans(fits.standard(tr,q['dose'][sl]))
            for method,r in budgets.items():
                members={'F':['O2','D2'],'DD':['D2','D2b']}.get(method,[method])
                bundle=[]
                for k in members:
                    net=fits.restore(path,k,r['steps'])
                    op='clear' if net.rule=='clear' else 'base'
                    bundle.append(forecast.roll(net,x,cs,op=op).numpy())
                out[method].append(np.mean(bundle,0))
        np.savez_compressed(forecast.ROOT/(key+'.npz'),**{k:np.concatenate(out[k],1) for k in sorted(out)})
    write(forecast.ROOT/'budget.json',{k:sha(forecast.ROOT/(k+'.npz')) for k in rules['limits']})


def cost_score(target):
    records=[]
    for key,digest in json.loads((forecast.ROOT/'budget.json').read_text()).items():
        file=forecast.ROOT/(key+'.npz')
        assert sha(file)==digest
        with np.load(file) as z:
            for method in z.files:
                y=z[method].mean(0)
                for j in range(9):
                    sl=slice(7*j,7*(j+1))
                    values=target['values'][sl,3:]
                    arm=target['arm'][sl]
                    row=score.menu_metrics(values,arm,y[sl],np.zeros(4),0.)
                    record={k:v for k,v in row.items() if k.startswith('mse_') or k in ('all_regret','switch_regret')}
                    records.append(dict(day=j//3+1,time_budget=key,method=method,**record))
    summary=score.reduce_menus(records,('time_budget','method'))
    score.write_table(Path('evidence/position_compute.csv'),summary)


def evaluate():
    for tag in TAGS:
        for mode in ('blind','observed'):
            forecast.verify_seal(tag,mode)
    data=fits.read_role('score')
    for tag in TAGS:
        actual=dict(data)
        if tag=='boundary':
            actual['values']=data['boundary']
        pred={}
        for mode in ('blind','observed'):
            with np.load(forecast.ROOT/tag/(mode+'.npz')) as z:
                assert not set(z.files)&set(pred)
                pred.update(dict(z))
        score.run(actual,pred,tag)
        if tag=='main':
            placement_layout.run(actual,pred,tag)
            cost_score(actual)


def mock():
    spec=json.loads(Path('evidence/placement_menu.json').read_text())
    arms=('stay','15','17','18')
    table=sorted((int(r['day']),float(r['dose']),int(w),arms.index(r['suffix']))
                 for r in spec['menu'] for w in r['well_ids'])
    train=dict(zip(['day','dose','well','arm'],map(np.asarray,zip(*table))))
    rng=np.random.default_rng(419)
    values=rng.standard_normal((63,13))
    train.update(values=values,boundary=values.copy())
    return train


def smoke():
    placement_law.run()
    fake=mock()
    here=Path.cwd()
    with TemporaryDirectory(dir='log') as folder:
        os.chdir(folder)
        try:
            for name in [fits.DATA,Path('evidence'),Path('log')]:
                name.mkdir(parents=True)
            # Use labelled synthetic trajectories and the real assignment pattern only.
            from placement_assemble import save
            data=Path('studies/test')
            save(fake,data)
            fits.DATA=data
            write('evidence/position_inputs.json',dict(roles={p.name:sha(p) for p in data.glob('*.npz')}))
            for day in [1,2,3]:
                tr=fits.inputs('main',day)
                path=fits.FITS/'main'/str(day)
                path.mkdir(parents=True)
                for name in SPECS:
                    weights,_,_=fits.fit(name,tr,fits.EVERY)
                    np.savez_compressed(path/(name+'.npz'),**{
                        k:np.repeat(v,fits.BUDGET//fits.EVERY,0) for k,v in weights.items()})
                write(path/'done.json',{p.name:sha(p) for p in sorted(path.iterdir())})
            # Blind prediction actually runs with the observation and scoring packets absent.
            for item in ('score','observe'):
                (data/(item+'.npz')).rename(data/(item+'.pending'))
            forecast.stage('main',False)
            (data/'observe.pending').rename(data/'observe.npz')
            forecast.stage('main',True)
            (data/'score.pending').rename(data/'score.npz')
            pred={}
            for mode in ('blind','observed'):
                forecast.verify_seal('main',mode)
                with np.load(forecast.ROOT/'main'/(mode+'.npz')) as z:
                    pred.update(dict(z))
            checked=score.run(fake,pred,'main')
            placement_layout.run(fake,pred,'main')
            numerical={k:json.loads((forecast.ROOT/'main'/(k+'.json')).read_text())['errors']
                       for k in ('blind','observed')}
            assert set(pred)==set(score.METHODS)
            for name in ('T','S','O','D','Sum','cutfit','R_keep','R_clear','R_direct','Cal'):
                x,c,y,_=fits.tensors(fits.inputs('main',1))
                net=Model(name)
                obs=y[:,:2] if net.rule.endswith('_obs') else None
                full=net(x,c,obs)
                full[2].square().sum().backward()
                assert all(torch.count_nonzero(z.grad[[0,1,3,4]])==0 for z in net.parameters())
        finally:
            os.chdir(here)
    write('evidence/position_smoke.json',dict(fixture='synthetic',removed_actual_and_observed=True,
          methods=len(pred),errors=numerical,seed_independence=True,score=checked['scores'],
          verification=checked['validation']))


if __name__=='__main__':
    setup()
    {'smoke':smoke,'cost':cost,'score':evaluate}[sys.argv[1]]()
