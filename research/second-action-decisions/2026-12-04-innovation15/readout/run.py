"""Nested leave-lineage-out evaluation on two sequential screens and a second plate."""
import argparse
from collections import defaultdict
from itertools import combinations
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

from edge_readout import center, comparison

ROOT=Path('/root/autodl-tmp')
OLD=ROOT/'lcw_branch_function_20261204.WfLjz3'
PREV=ROOT/'lcw_predictive_distance_20261204a/results'
sys.path.extend([str(OLD),str(ROOT/'lcw_stage2_direction100_20261204')])
from fit import panels
from score import assess, choices

GAINS=(0., .5, 1., 2., 4.)
ROUNDS=[f'R{i:02d}' for i in range(9,16)]


def trials(keys):
    d={k:[k] for k in ROUNDS}
    for ker in ['linear','rbf']:
        d['direct_'+ker]=[k for k in keys if k.startswith('direct_'+ker+'_')]
    d['direct_tuned']=d['direct_linear']+d['direct_rbf']
    return d


def selection(x,m,rep,ids,stage,tr):
    stats=defaultdict(list)
    for g in np.unique(ids[tr]):
        fit=tr[ids[tr]!=g]
        val=tr[(ids[tr]==g)&np.isin(stage[tr],stage[fit])]
        if len(val)==0: continue
        b,dd=comparison(x,m,rep,ids,stage,fit,val,False)
        y=np.nanmean(rep[val],axis=2)
        scale=max(float(np.nanstd(rep[fit])),1.e-6)
        for name,options in trials(dd).items():
            for key in options:
                for gain in GAINS:
                    p=b+gain*dd[key]
                    cost=(y.max(1)-(choices(p)*y).sum(1)).mean()
                    err=(center(p-y)**2).mean()
                    stats[name,key,gain].append([cost/scale,err/scale**2])
    chosen={}
    for name in [*ROUNDS,'direct_linear','direct_rbf','direct_tuned']:
        options=[(round(float(np.mean(v,0)[0]),12),round(float(np.mean(v,0)[1]),12),g,k)
                 for (n,k,g),v in stats.items() if n==name]
        _,_,g,k=min(options)
        chosen[name]=(k,g)
    return chosen


def possible(base,delta):
    # Exact feasible intervals for each action under a query-specific gain in [0,4].
    ok=[]
    for k in range(len(base)):
        d=delta[k]-delta
        b=base-base[k]
        if np.any((np.abs(d)<1.e-12)&(b>1.e-10)):
            ok.append(False);continue
        lo=max(0.,np.max(b[d>1.e-12]/d[d>1.e-12],initial=-np.inf))
        hi=min(4.,np.min(b[d < -1.e-12]/d[d < -1.e-12],initial=np.inf))
        ok.append(lo<=hi+1.e-10)
    return ok


def crossed_screen():
    import pyreadr
    origin=ROOT/'lcw_midpoint_diagnosis100_20261203'
    spec=importlib.util.spec_from_file_location('busch_loader',origin/'data.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    prev=Path.cwd()
    try: os.chdir(origin); p=module.busch()
    finally: os.chdir(prev)
    first=pyreadr.read_r(str(ROOT/'lcw_switch50_20261203.eNV2CA/panscreen.rds'))[None]
    first=first[(abs(first.Dose.astype(float)-.1)<1.e-6)&(first.Treatment=='Vemurafenib')&first.Name.isin(p.acts)&first.CellLine.isin(p.ids)]
    tab=first.pivot(index='CellLine',columns='Name',values='Toxicity').loc[:,p.acts].dropna()
    idx=np.array([p.ids.index(n) for n in sorted(tab.index)])
    assert len(idx)==4
    y=np.full_like(p.y,np.nan); y[idx]=tab.loc[np.array(p.ids)[idx]].to_numpy()
    return ('Busch',np.array(p.ids),p.protocol,p.s,p.s+p.delta,p.repy,p.acts,y,idx)


def collect(out,tag,ids,stage,x,m,rep,acts,external=None,eligible=None):
    ids=np.asarray(ids).astype(str);stage=np.asarray(stage).astype(str)
    ids_for_test=ids if eligible is None else ids[eligible]
    rows=[]; folds=[]; records={}; predictions=defaultdict(list); poison=0.
    for fi,(l,r) in enumerate(combinations(np.unique(ids_for_test),2)):
        tr=np.flatnonzero((ids!=l)&(ids!=r))
        tests=[]
        for s in np.unique(stage[tr]):
            a=np.flatnonzero((ids==l)&(stage==s));b=np.flatnonzero((ids==r)&(stage==s))
            if len(a)==len(b)==1:tests.extend([a[0],b[0]])
        if not tests:continue
        t=np.array(tests);sw=np.arange(len(t)).reshape(-1,2)[:,::-1].ravel()
        b,d=comparison(x,m,rep,ids,stage,tr,t,save=out/f'{tag}-{fi}.npz')
        rule=selection(x,m,rep,ids,stage,tr)
        records[fi]=dict(held=[l,r],rule=rule)
        if fi==0:
            hidden=np.isin(ids,[l,r]); m0=m.copy();m0[hidden]=88.
            r0=rep.copy();r0[hidden]=33.
            bb,dd=comparison(x,m0,r0,ids,stage,tr,t)
            assert rule==selection(x,m0,r0,ids,stage,tr)
            poison=max([np.max(np.abs(b-bb))]+[np.max(np.abs(d[k]-dd[k])) for k in d if 'restart' not in k])
            assert poison==0.
        batch={'common':b}
        for label,(k,g) in rule.items():
            batch[label]=b+g*d[k]
            if label in ROUNDS:
                batch[label+'_unit']=b+d[k]
                batch[label+'_swap']=b+g*d[k][sw]
        k,g=rule['R15']
        batch['restart']=b+g*d['restart15']
        batch['restart_swap']=b+g*d['restart15'][sw]
        batch['restart_unit']=b+d['restart15']
        batch['restart_swap_unit']=b+d['restart15'][sw]
        for name in ('direct_linear_1.0','direct_rbf_1.0'):batch[name+'_unit']=b+d[name]
        batch['reach15']=np.array([possible(bi,di) for bi,di in zip(b,d['R15'])])
        for name,p in batch.items():predictions[name].append(p)
        rows.extend(t.tolist());folds.extend([fi]*len(t))
    allp={n:np.vstack(p) for n,p in predictions.items()}
    rows=np.array(rows)
    ys=np.nanmean(rep,axis=2) if external is None else external
    y=ys[rows]
    assert np.isfinite(y).all()
    prior=PREV/f'{tag}.npz'
    if prior.exists():
        with np.load(prior) as pdata:
            assert np.array_equal(rows,pdata['row'])
            for k in ('joint','direct_tuned','linear_chain'):
                allp['previous_'+k]=pdata[k]
    f=out/(tag+'.npz');np.savez_compressed(f,**allp,ids=ids[rows],stage=stage[rows],row=rows,truth=y,rep=rep[rows],fold=folds,actions=np.array(acts).astype(str))
    metrics={};by={}; choice={}; uncertain={}
    for name,p in allp.items():
        if name=='reach15': continue
        metrics[name],by[name]=assess(p,y,rep[rows],ids[rows],stage[rows],rows,rows.reshape(-1,2)[:,::-1].ravel())
        if external is not None:
            metrics[name].pop('both_hits');metrics[name].pop('distinct_stable_pairs')
        choice[name]=int(np.sum((choices(p)!=choices(allp['R15'])).any(1)))
    for name in ('common','direct_tuned','R15_swap'):
        jack=[]
        for g in np.unique(ids[rows]):
            ss=(ids[rows[::2]]!=g)&(ids[rows[1::2]]!=g); take=np.repeat(ss,2)
            def measure(p):
                rr=rows[take];return assess(p[take],y[take],rep[rr],ids[rr],stage[rr],rr,rr.reshape(-1,2)[:,::-1].ravel())[0]
            a=measure(allp['R15']);b=measure(allp[name])
            jack.append([a['regret']-b['regret'],a['interaction_rmse']-b['interaction_rmse']])
        uncertain[name]=np.array(jack).T.tolist()
    reach=allp['reach15']; accessible_best=np.max(np.where(reach,y,-np.inf),axis=1)
    return dict(independent=len(np.unique(ids[rows])),unique_menus=len(np.unique(rows)),fold_records=len(rows),
                fold_selection=records,metrics=metrics,by_lineage=by,changed_vs_R15=choice,
                R15_minus_ref_if_lineage_deleted=uncertain,poison_max=float(poison),
                reach_per_query=np.unique(reach.sum(1),return_counts=True)[0].tolist(),
                can_improve_common_at_any_gain=int(np.sum(accessible_best>(choices(allp['common'])*y).sum(1)+1.e-10)))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir()
    for panel in (*panels(),crossed_screen()):
        tag=panel[0]
        result=collect(out,*panel)
        (out/(tag+'-scores.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
        print(tag,result['fold_records'],result['metrics']['R15'],result['changed_vs_R15']['R15_swap'],flush=True)
