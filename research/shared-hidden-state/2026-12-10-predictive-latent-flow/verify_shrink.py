"""Verify cross-fitted shrinkage targets, endpoint identity, and transfer to new wells."""

import argparse
import json
from pathlib import Path

import numpy as np

from verify import (Audit, GAUSS, GAUSS_WEIGHT, HOURS, TIMES, check_ridge, coordinates, direct_x,
                    encode, field, integrate, normalized_weights, ridge_response, sha)


PARAMS = ('mean','scale','bias','coef')
METHODS = ('fm0','fm05','fm1','teacher','distill')


def load(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def paired_edges(z,dose,inhibit,wt):
    for j,t in enumerate(TIMES):
        initial=z[:,j]
        active=inhibit*(t>=149)
        yield field(initial,dose,active,t+2.5,149),z[:,j+1]-initial,wt


def verify_inner_and_flow(p, enc_history, ids, fold, inner_records, weights, audit):
    z=encode(weights,fold+'_rrr',enc_history[ids])
    dose=np.log1p(p['dose'][ids])/np.log(11)
    inhibit=p['arm'][ids]=='inhibit'
    dates=p['date'][ids]
    expected=np.empty_like(z[:,1:]); used=np.zeros(len(z),dtype=int)
    for iday, day in enumerate(np.unique(dates)):
        tag='inner'+str(iday); key=fold+'_'+tag
        hold=dates==day; tr=~hold
        assert set(dates[tr]).isdisjoint(dates[hold]) and len(set(dates[tr]))==1
        assert inner_records[tag]['excluded_date']==day and inner_records[tag]['training_dates']==sorted(set(dates[tr]))
        np.testing.assert_array_equal(weights[key+'_train_source_row'],p['source_row'][ids[tr]])
        mass=normalized_weights(p,ids[tr])
        check_ridge(weights,key,paired_edges(z[tr],dose[tr],inhibit[tr],mass),.01,audit)
        for j,t in enumerate(TIMES):
            initial=z[hold,j]
            active=inhibit[hold]*(t>=149)
            expected[hold,j]=initial+ridge_response(weights,key,field(initial,dose[hold],active,t+2.5,149))
        used[hold]+=1
    np.testing.assert_array_equal(used,np.ones(len(used),dtype=int))
    w=normalized_weights(p,ids)
    for name,lam in [('fm0',0.),('fm05',.5),('fm1',1.),('distill',0.)]:
        def batches():
            for j,t in enumerate(TIMES):
                a=z[:,j]
                endpoint=(1-lam)*expected[:,j]+lam*z[:,j+1]
                delta=endpoint-a
                active=inhibit*(t>=149)
                if name=='distill':
                    yield field(a,dose,active,t+2.5,149),delta,w
                else:
                    for u,q in zip(GAUSS,GAUSS_WEIGHT):
                        yield field(a+delta*u,dose,active,t+u*5,149),delta/HOURS,w*q
        check_ridge(weights,fold+'_'+name,batches(),.01,audit)


def aliases(weights,fold,name):
    tag='check_'+('step' if name in ('teacher','distill') else 'fm')
    renamed={tag+'_'+s:weights[fold+'_'+name+'_'+s] for s in PARAMS}
    renamed.update({'check_reader_'+s:weights[fold+'_reader_'+s] for s in PARAMS})
    return renamed,tag


def verify_low_dose(extra, forecasts, folds, weights, audit):
    ids=np.argsort(extra['source_row'])
    order=np.argsort(forecasts['source_row'])
    assert len(np.unique(extra['source_row']))==len(ids)
    for key in ('source_row','date','well','plate','arm','dose'):
        np.testing.assert_array_equal(extra[key][ids],forecasts[key][order])
    assert np.all(extra['dose']==.3164) and np.all(forecasts['cut']==179)
    np.testing.assert_array_equal(extra['cut'],np.where(extra['arm']=='inhibit',179,149))
    np.testing.assert_array_equal(extra['cut'][ids],forecasts['original_cut'][order])
    raw=extra['y'][ids]
    x,observed=coordinates(raw)
    audit.check('new_measured_blocks',observed,forecasts['truth'][order])
    for fold,day in folds.items():
        use=np.flatnonzero(extra['date'][ids]==day)
        assert len(use) and set(extra['arm'][ids[use]])=={'inhibit','continue'}
        these=order[use]
        fact=(extra['arm'][ids[use]]=='inhibit').astype(float)
        start=encode(weights,fold+'_rrr',x[use,0]); observed_mid=encode(weights,fold+'_rrr',x[use,26])
        assert TIMES[26]==179
        # Deterministic counterfactual deployment uses only the real initial history, dose and time.
        # The measured middle is allowed solely in the explicit restart arm.
        d=np.log1p(.3164)/np.log(11)
        donor=np.full(len(use),-1)
        wells=np.column_stack((extra['plate'][ids[use]],extra['well'][ids[use]]))
        for pair in np.unique(wells,axis=0):
            group=np.flatnonzero((wells==pair).all(1))
            if len(group)>1:donor[group]=group[np.arange(len(group))-1]
        np.testing.assert_array_equal(forecasts['swap_donor_source_row'][these],
                                      np.where(donor<0,-1,extra['source_row'][ids[use[donor]]]))
        for name in METHODS:
            renamed,key=aliases(weights,fold,name)
            sub=1 if key.endswith('_step') else 4
            prefix,mid=integrate(renamed,key,start,d,0.,TIMES[:26],179,sub)
            audit.check('new_'+name+'_mid',forecasts[name+'_mid'][these],mid)
            swap=start+(mid[donor]-start[donor]);swap[donor<0]=np.nan
            for suffix,z,a in [('',mid,fact),('_if_continue',mid,0.),('_if_inhibit',mid,1.),
                               ('_swap',swap,fact),('_skip',start,fact),('_restart',observed_mid,fact)]:
                future,_=integrate(renamed,key,z,d,a,TIMES[26:],179,sub)
                audit.check('new_'+name+suffix,np.column_stack((prefix,future)),forecasts[name+suffix][these])
        for typ,state in [('raw',raw[use,34:49]),('history',x[use,0])]:
            name='direct_'+typ
            design=direct_x(state,d)
            g0,g1=[ridge_response(weights,fold+'_'+name+'_g'+str(bit),design) for bit in (0,1)]
            inhibited=g0.copy();inhibited[:,26:] += g1[:,20:22]-g0[:,20:22]
            for suffix,curve in [('_if_inhibit',inhibited),('_if_continue',g0),('',np.where(fact[:,None]==1,inhibited,g0))]:
                audit.check('new_'+name+suffix,forecasts[name+suffix][these],curve)


def compare_parent(parent, child, audit):
    for k in ('source_row','dose','cut','original_cut','arm','date','plate','well','swap_donor_source_row'):
        np.testing.assert_array_equal(child[k],parent[k])
    np.testing.assert_array_equal(child['truth'],parent['truth'])
    for new,old in [('fm1','rrr_fm'),('teacher','rrr_step')]:
        for suffix in ['','_if_continue','_if_inhibit','_mid','_skip','_swap','_restart']:
            audit.check('parent_identity_'+new+suffix,child[new+suffix],parent[old+suffix])
    for name in ('direct_raw','direct_history'):
        for suffix in ('','_if_continue','_if_inhibit'):
            audit.check('parent_identity_'+name+suffix,child[name+suffix],parent[name+suffix])


def main(args):
    parent_weights=load(args.reference/'weights.npz')
    weights=load(args.out/'weights.npz')
    p=load(args.panel); extra=load(args.extra)
    parent_manifest=json.loads((args.reference/'manifest.json').read_text(encoding='utf8'))
    manifest=json.loads((args.out/'manifest.json').read_text(encoding='utf8'))
    assert sha(args.panel)==parent_manifest['input_sha256']
    assert manifest['lambdas']=={'fm0':0.,'fm05':.5,'fm1':1.}
    assert manifest['parent_weights_sha256']==sha(args.reference/'weights.npz') and manifest['extra_sha256']==sha(args.extra)
    clean=np.isfinite(p['y'][:,34:189]).all(1);p={k:v[clean] for k,v in p.items()}
    assert np.isfinite(extra['y'][:,34:189]).all()
    original_wells=set(zip(p['date'],p['plate'],p['well']))
    new_wells=set(zip(extra['date'],extra['plate'],extra['well']))
    assert new_wells.isdisjoint(original_wells) and set(extra['source_row']).isdisjoint(p['source_row'])
    assert set(extra['date'])==set(p['date'])
    allowed=np.isin(p['dose'],[0.,1.,10.])&(p['cut']==149)
    audit=Audit(); x,_=coordinates(p['y'])
    held={}
    for fold,r in parent_manifest['folds'].items():
        day=r['held_date'];held[fold]=day
        assert manifest['folds'][fold]['held_date']==day
        ids=np.flatnonzero(allowed&(p['date']!=day))
        np.testing.assert_array_equal(weights[fold+'_train_source_row'],p['source_row'][ids])
        np.testing.assert_array_equal(parent_weights[fold+'_train_source_row'],p['source_row'][ids])
        for suffix in ('xmean','xscale','axes'):
            np.testing.assert_array_equal(weights[fold+'_rrr_'+suffix],parent_weights[fold+'_rrr_'+suffix])
        for name,prev in [('reader','reader'),('teacher','step'),('fm1','fm')]:
            for q in PARAMS:
                audit.check('frozen_weights_'+name,weights[f'{fold}_{name}_{q}'],parent_weights[f'{fold}_rrr_{prev}_{q}'])
        verify_inner_and_flow(p,x,ids,fold,manifest['folds'][fold]['inner'],weights,audit)
    groups=[f'dose{d}_{t}' for d in ('1','10','3.164') for t in ('15h','18h')]
    for name in groups:
        parent=load(args.reference/name/'predictions.npz')
        child=load(args.out/name/'predictions.npz')
        compare_parent(parent,child,audit)
    new=load(args.out/'dose0.3164_18h'/'predictions.npz')
    verify_low_dose(extra,new,held,weights,audit)
    receipt=dict(checked_values=audit.counts,max_abs_error=audit.max_abs_error,
                 held_dates=held,new_physical_wells=len(new_wells),new_cells=len(extra['y']),
                 parent_reproduction_panels=groups,inner_teacher_folds=sum(len(x['inner']) for x in manifest['folds'].values()),
                 sha256={'source':sha(args.panel),'extra':sha(args.extra),'parent_weights':sha(args.reference/'weights.npz'),
                         'shrink_weights':sha(args.out/'weights.npz')})
    (args.out/'shrink_verify.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('Verified',sum(audit.counts.values()),'values including',len(new_wells),'new wells')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('panel','extra','reference','out'):parser.add_argument('--'+key,type=Path,required=True)
    main(parser.parse_args())
