"""Recompute summary metrics and verify held-set separation from saved source indices."""
from itertools import combinations
import hashlib
import json
from pathlib import Path

import numpy as np
from rna import SOURCE, METHODS, groups
from combinations import SOURCE as FUNCTION


def macro(v,labels):
    return float(np.mean([np.mean(v[labels==u]) for u in np.unique(labels)]))


def rms(y):
    return np.sqrt(np.mean(y*y,axis=-1))


def score_rna(out,destination):
    d=np.load(SOURCE)
    pred=np.load(out/'rna-pred.npz')
    row=pred['rows']
    y,x,k,bg,rep,dose=[d[n][row] for n in ('y','x','drug','bg','rep','dose')]
    assert len(np.unique(row))==len(row) and np.all(d['h'][row]==24)
    # Index each matched source by background, biological replicate, compound and dose.
    # The handful of nonunique groups are averaged before constructing line contrasts.
    count={}
    for i,keys in enumerate(zip(k,dose,rep,bg)):
        count.setdefault(keys,[]).append(i)
    contrast=[(left,right,drug) for drug in np.unique(k) for dd in np.unique(dose)
           for rr in np.unique(rep) for bb,cc in combinations(np.unique(bg),2)
           if (left:=count.get((drug,dd,rr,bb))) and (right:=count.get((drug,dd,rr,cc)))]
    result={}
    for regime in ('line','drug','crossed'):
        tests=[]
        for fp in out.glob('split-'+regime+'-*.npz'):
            s=np.load(fp)
            tr,te=s['train'],s['test']
            assert not set(te)&set(tr)
            if regime!='line':
                assert not set(d['drug'][tr]) & set(d['drug'][te])
            if regime!='drug':
                assert not set(d['bg'][tr]) & set(d['bg'][te])
            tests.extend(te)
        assert np.array_equal(np.sort(tests),row)
        result[regime]={}
        for method in METHODS:
            err=pred[f'{regime}_{method}']-y
            errors=rms(err)
            # Matched expression-response contrast cancels the same vehicles in the errors.
            pair=rms(np.stack([err[left].mean(0)-err[right].mean(0) for left,right,_ in contrast]))
            result[regime][method]={'rmse':macro(errors,k),
                'cross_line_delta_rmse':macro(pair,np.asarray([drug for _,_,drug in contrast])),
                'line':{str(b):macro(errors[bg==b],k[bg==b]) for b in np.unique(bg)}}
    paths=np.load(out/'chain-pred.npz'); p,q=paths['p'],paths['q']
    assert np.array_equal(np.stack((p,q),1),d['pairs'])
    chain={}
    for name in paths.files:
        if name not in ('p','q'):
            chain[name]=macro(rms(paths[name]-d['y'][q]),d['drug'][q])
    destination.update(rna=result,chain=chain,placements=len(contrast),cells=int(d['count'][row].sum()),
        wells=len(row),drugs=len(set(k)),lines=list(np.unique(bg)),path_drugs=len(set(d['drug'][p])),
        paths=len(q),physical_plates=len(np.unique(d['label'][row,2])),
        distinct_sources=len(np.unique(x,axis=0)),replicates=list(np.unique(rep)))


def score_combinations(out,destination):
    raw=np.load(FUNCTION); data=np.load(out/'combo.npz')
    ids,stage,actions=raw['ids'],raw['stage'],raw['actions']
    row=data['test']; folds=data['combo_fold']
    actual=raw['rep'][row].mean(-1)
    fam=np.array([s.rstrip('0123456789') for s in stage])
    mask=((np.searchsorted(np.unique(fam),fam)[:,None]+groups(actions,4)[None,:])%4)[row]==folds[:,None]
    assert (mask.sum(1)==12).all()
    for pair in np.unique(data['pair']):
        select=data['pair']==pair
        test_ids=np.unique(ids[row[select]])
        assert len(test_ids)==2
        w=np.load(out/f'combo-weights-{pair}.npz')
        for f in range(4):
            for a in range(len(actions)):
                subset=select&(folds==f)&mask[:,a]
                if not subset.any():continue
                train=w[f'{f}_{a}_open_training_rows']
                assert set(ids[train]).isdisjoint(test_ids)
                assert set(fam[train]).isdisjoint(fam[row[subset]]) and len(train)>0
    result={}
    for key in ('common','direct','direct_full','open','skip','swap','restart'):
        v=data[key]
        assert np.array_equal(np.isfinite(v),mask)
        ranking=np.where(mask,v,-np.inf)
        true=np.where(mask,actual,-np.inf)
        best=np.isclose(ranking,ranking.max(1,keepdims=True),rtol=0,atol=1e-10)
        utility=(actual*best).sum(1)/best.sum(1)
        regret=true.max(1)-utility
        err=np.sqrt(np.where(mask,(v-actual)**2,0).sum(1)/mask.sum(1))
        def unit_means(val):
            return {g:float(np.mean([val[(row==r)].mean() for r in np.unique(row[ids[row]==g])]))
                    for g in np.unique(ids[row])}
        by_unit=unit_means(regret)
        result[key]=dict(regret=float(np.mean(list(by_unit.values()))),by_unit=by_unit,
                         rmse=float(np.mean(list(unit_means(err).values()))),
                         changed_vs_open=int(np.sum(np.argmax(ranking,1)!=np.argmax(np.where(
                             mask,data['open'],-np.inf),1))))
    destination.update(combinations=result,combination_pair_folds=len(np.unique(data['pair'])),
        combination_test_submenus=len(row),distinct_regimen_drug=len(set(
            (fam[r],actions[a]) for i,r in enumerate(row) for a in np.flatnonzero(mask[i]))),
        combinations_distinct_menus=len(np.unique(row)),submenus_per_menu=4,
        combo_lineages=len(np.unique(ids[row])),actions_per_submenu=12)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('results'))
    opts=p.parse_args(); report={}
    score_rna(opts.out,report); score_combinations(opts.out,report)
    report['source_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (SOURCE,FUNCTION)}
    (opts.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print({s:[round(v['rmse'],6) for v in report['rna'][s].values()] for s in report['rna']})
    print({s:round(v['regret'],6) for s,v in report['combinations'].items()})
