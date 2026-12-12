"""Population effects and decision utility after the branch fits are sealed."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from branch_angle import ROOT,DAYS,KINDS,SEEDS,check_files
from placement_fit import read_role
import placement_forecast as forecast
from placement_score import DOSES,arm_average,menu_metrics,training_summary,write_table
from sources import sha,write


def sealed(tag,timing):
    check_files(ROOT/tag/'weights.json')
    p=ROOT/tag/(timing+'.npz')
    assert sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
    with np.load(p) as f:
        pred=dict(f)
    forecast.verify_seal(tag,'blind')
    with np.load(forecast.ROOT/tag/'blind.npz') as old:
        for name in ('ridge','mean','F','persist'):
            pred[name]=old[name]
    assert all(v.shape==(5,63,4,10) for v in pred.values())
    return pred


def cos(p,q):
    x,y=p-p.mean(),q-q.mean()
    return float(x@y/max(np.linalg.norm(x)*np.linalg.norm(y),1.e-10))


def menus(tag,timing,pred,data):
    result=[]
    d=dict(data)
    if tag=='boundary':
        d['values']=d['boundary']
    groups={(j,c):np.flatnonzero((d['day']==j)&(d['dose']==c)) for j in DAYS for c in DOSES}
    for j in DAYS:
        ref,prior,weak=training_summary(d,groups,j,tag)
        for i,c in enumerate(DOSES):
            keep=groups[j,c]
            assert len(keep)==7
            target=d['values'][keep,3:]
            actual=d['arm'][keep]
            y=arm_average(target[:,-1]-target[:,1],actual)
            forecast_constant=np.zeros((5,7,4,10))
            forecast_constant[:,:,:,-1]=prior
            for name,v in [*((k,q[:,keep]) for k,q in pred.items()),('constant',forecast_constant)]:
                for s,p in [('mean',v.mean(0)),*zip(SEEDS,v)]:
                    res=menu_metrics(target,actual,p,ref[i],weak)
                    m=(p[:,:,-1]-p[:,:,1]).mean(0)
                    row=dict(tag=tag,timing=timing,day=j,dose=c,method=name,seed=s,
                             primary=res['mse_mixed_change_primary'],
                             switch=res['mse_mixed_change_switch'],fact=res['mse_factual_change'],
                             b22=res['mse_b22'],level=res['mse_factual_level'],
                             wide_cos=cos(m,y),switch_cos=cos(m[1:],y[1:]),
                             seen_cos=cos(m[[0,1,3]],y[[0,1,3]]),
                             signed=(m[1]-m[3])/np.sqrt(2),truth=(y[1]-y[3])/np.sqrt(2),
                             residual=((m[1]-m[3])-(y[1]-y[3]))**2/2)
                    for lab in ('all','switch'):
                        for key in ('hit','direction','choice','regret'):
                            row[lab+'_'+key]=res[lab+'_'+key]
                    result.append(row)
    return result


def summarize(raw):
    cache=defaultdict(list)
    for r in raw:
        for day in ('all',r['day']):
            cache[r['tag'],r['timing'],r['method'],r['seed'],day].append(r)
    output=[]
    sqrt=('primary','switch','fact','b22','level','residual')
    metrics=(*sqrt,'wide_cos','switch_cos','seen_cos','all_direction','switch_direction',
             'all_regret','switch_regret','all_hit','switch_hit')
    for (tag,timing,method,seed,day),rows in cache.items():
        assert len(rows)==(9 if day=='all' else 3)
        r=dict(tag=tag,timing=timing,method=method,seed=seed,day=day)
        for name in metrics:
            mean=np.mean([a[name] for a in rows])
            r[name]=float(np.sqrt(mean) if name in sqrt else mean)
        if method=='constant':
            for k in ('fact','b22','level'):
                r[k]=None
        output.append(r)
    return output


def contrasts(summary):
    items=[]
    modes=sorted({(r['tag'],r['timing']) for r in summary})
    for tag,timing in modes:
        idx={(r['method'],r['seed'],r['day']):r for r in summary if r['tag']==tag and r['timing']==timing}
        for kind in KINDS:
            key=kind+'_angle'
            bases=[kind+'_'+k for k in ('base','effect','swap','reverse')]+['ridge','constant']
            if kind=='T':
                bases+=['D_angle','O_angle','T_angle_clear','T_angle_swap_h']
            for b in bases:
                for metric in ('primary','switch','all_regret','switch_regret'):
                    def get(name,s='mean',j='all'):
                        return idx[name,s,j][metric]
                    a,z=get(key),get(b)
                    days=sum(get(key,j=j)<get(b,j=j) for j in DAYS)
                    seeds=sum(get(key,s)<get(b,s) for s in SEEDS)
                    threshold=.9 if 'regret' in metric else .95
                    items.append(dict(tag=tag,timing=timing,method=key,against=b,metric=metric,
                         diff=a-z,gain=1-a/z if z>0 else None,days=days,seeds=seeds,
                         qualifies=bool(z>0 and a<=z*threshold and days==3 and seeds>=4)))
    return items


def run():
    sources={(a,b):sealed(a,b) for a,b in [('main','full'),('main','timed'),('boundary','full')]}
    d=read_role('score')
    raw=[r for (a,b),p in sources.items() for r in menus(a,b,p,d)]
    summary=summarize(raw)
    diff=contrasts(summary)
    main=[r for r in summary if r['tag']=='main' and r['timing']=='full' and
          r['day']=='all' and r['seed']=='mean']
    prior=Path('evidence/position_main_summary.csv')
    if prior.is_file():
        with prior.open() as f:
            old={r['method']:r for r in csv.DictReader(f)}
        for r in main:
            name=r['method'].removesuffix('_base')
            if name in ('T','O','D','ridge','mean','persist','F'):
                assert abs(r['primary']-float(old[name]['rmse_mixed_change_primary']))<1.e-8
    write_table(Path('evidence/branch_angles.csv'),main)
    write_table(Path('evidence/branch_contrasts.csv'),diff)
    write_table(Path('evidence/branch_daily.csv'),[r for r in summary if r['seed']=='mean' or r['day']=='all'])
    write_table(ROOT/'menus.csv',raw)
    gates={}
    for k in KINDS:
        def ok(r):
            return (r['method']==k+'_angle' and r['metric'] in ('primary','switch') and
                    r['against'] in (k+'_base',k+'_effect'))
        eligible=[r for r in diff if ok(r) and r['timing']=='full' and r['tag']=='main']
        assert len(eligible)==4
        gates[k]=dict(beats_both_on_both=all(r['qualifies'] for r in eligible),
                      threshold_wins=sum(r['qualifies'] for r in eligible))
    write('evidence/branch_gates.json',gates)


if __name__=='__main__':
    run()
