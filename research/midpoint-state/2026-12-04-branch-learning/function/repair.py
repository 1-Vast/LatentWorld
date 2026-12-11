"""Frozen scalar repair and a within-plate reliability control."""
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from fit import ARCHIVE, OUTPUT, centered, fit_fold, panels
from score import assess, menu_average


def other_panel():
    path = ARCHIVE / 'lcw_stage2_amplitude50_20261204'
    sys.path.insert(0, str(path))
    from secondary import ttc
    os.chdir(path)
    try:
        data, _ = ttc()
    finally:
        os.chdir(OUTPUT)
    return ('TTC466', data.ids, data.context, data.start, data.middle,
            data.all_doses[:,3], data.acts)


def splits(ids, stages, pool):
    for held in combinations(np.unique(ids[pool]), 2):
        fit=pool[~np.isin(ids[pool], held)]
        if len(np.unique(ids[fit])) < 2:
            continue
        te=[]
        for stage in np.unique(stages[fit]):
            a=pool[(ids[pool]==held[0]) & (stages[pool]==stage)]
            b=pool[(ids[pool]==held[1]) & (stages[pool]==stage)]
            if len(a) and len(b):
                assert len(a)==len(b)==1
                te.extend([a[0], b[0]])
        if te:
            yield fit,np.array(te)


def contrast(a):
    a=centered(a)
    return a[::2]-a[1::2]


def study(panel, out):
    tag,ids,stage,x,mid,rep,_=panel
    ids,stage=np.array(ids).astype(str),np.array(stage).astype(str)
    utility=np.nanmean(rep,axis=-1)
    assert np.isfinite(utility).all()
    pool=np.arange(len(ids))
    indices=[]; partners=[]; group_scales=[]; scale_reasons=[]; archive={}; folds=[]
    for fold,(tr,te) in enumerate(splits(ids,stage,pool)):
        xy=xx=0.; inner_pairs=0
        for inner,valid in splits(ids,stage,tr):
            inner_pairs+=1
            cols,_=fit_fold(ids,stage,x,mid,utility,inner,valid)
            update=contrast(cols['branch_open']-cols['skip'])
            error=contrast(utility[valid]-cols['skip'])
            xy+=float(np.mean(update*error))
            xx+=float(np.mean(update**2))
        alpha=float(np.clip(xy/xx,0,1)) if xx>1.e-15 else 0.
        if not inner_pairs:
            reason='no_eligible_lineage_pair'
        elif xx<=1.e-15:
            reason='zero_calibration_direction'
        else:
            reason='nonpositive_alignment' if xy<=0 else 'positive_alignment'
        scale_reasons.append(dict(reason=reason,inner_pairs=inner_pairs,xy=xy,xx=xx))
        models,_=fit_fold(ids,stage,x,mid,utility,tr,te)
        models['shrunk']=models['skip']+alpha*(models['branch_open']-models['skip'])
        models['shrunk_swap']=models['skip']+alpha*(models['branch_swap']-models['skip'])
        for key in ['common','direct','direct_full','skip','state_open','branch_open','branch_swap','branch_restart','shrunk','shrunk_swap']:
            archive.setdefault(key,[]).append(models[key])
        group_scales.append(alpha); indices.extend(te);partners.extend(te.reshape(-1,2)[:,::-1].ravel());folds.extend([fold]*len(te))
    i,j=np.array(indices),np.array(partners); data={k:np.vstack(v) for k,v in archive.items()}
    np.savez_compressed(out / (tag+'.npz'),**data,truth=utility[i],rep=rep[i],row=i,partner=j,ids=ids[i],stage=stage[i],fold=folds)
    scores={k:assess(v,utility[i],rep[i],ids[i],stage[i],i,j)[0] for k,v in data.items()}
    # Each pair uses only drugs with all three replicates on both lineages.
    rows=[]; stages=[]; oracle=[]; zero=[]; counts=[]
    for u,v in zip(i[::2],i[1::2]):
        valid_drugs=np.isfinite(rep[[u,v]]).all(axis=(0,2))
        count=int(valid_drugs.sum())
        if count<2:
            continue
        differences=rep[u,valid_drugs]-rep[v,valid_drugs]
        actual=differences-differences.mean(0)
        factor=2*count/(count-1)
        a=[];b=[]
        for k in range(3):
            rest=[l for l in range(3) if l!=k]
            a.append(factor*np.mean((actual[:,rest].mean(1)-actual[:,k])**2))
            b.append(factor*np.mean(actual[:,k]**2))
        oracle.extend([np.mean(a)]*2);zero.extend([np.mean(b)]*2)
        rows.extend([ids[u],ids[v]]);stages.extend([stage[u],stage[v]]);counts.append(count)
    rr={}
    for key,values in [('mean_of_two_replicates',oracle),('zero_interaction',zero)]:
        per=menu_average(np.asarray(values),np.asarray(rows),np.asarray(stages))
        rr[key]=float(np.sqrt(np.mean(list(per.values()))))
    return dict(primary=scores,scales=group_scales,independent_origins=len(np.unique(ids[i])),menus=len(set(i)),
                scale_diagnostics=scale_reasons,reliability=rr,
                replicate_pairs=len(counts),replicate_drug_count_range=[min(counts),max(counts)])


if __name__=='__main__':
    output=Path(sys.argv[1]);output.mkdir(exist_ok=True)
    results={}
    for panel in panels():
        results[panel[0]]=study(panel,output)
    third=other_panel()
    results[third[0]]=study(third,output)
    (output/'repair.json').write_text(json.dumps(results,indent=2))

