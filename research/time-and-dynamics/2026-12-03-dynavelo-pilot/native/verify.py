"""Independently rescore each held trajectory against the source archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def check(run, archive, checkpoint):
    report = json.loads((run/'metrics.json').read_text())
    p = np.load(run/'forecasts.npz',allow_pickle=False)
    raw = np.load(archive,allow_pickle=False)
    stats = torch.load(checkpoint, map_location='cpu',weights_only=False)['stats']
    ids = np.flatnonzero((raw['split']=='test') & (raw['step_index']==0))
    paths = list(p['paths'])
    a = np.array([ids[list(raw['trajectory_id'][ids]).index(path)] for path in paths])
    end = {t:j for j,t in enumerate(raw['trajectory_id']) if raw['step_index'][j]==1}
    b = np.array([end[path] for path in paths])
    assert np.array_equal(raw['group_id'][a],p['groups'])
    assert len(np.unique(p['groups']))==len(a)==7
    def observed(side,rows):
        raw_x = raw[side+'_x'][rows].astype(float)
        return ((raw_x-np.asarray(stats['mean']))/np.asarray(stats['std'])).mean(1)
    x,m,y=observed('source',a),observed('target',a),observed('target',b)
    observed_diff=max(np.max(abs(ref-p[k])) for ref,k in ((x,'origin'),(m,'midpoint'),(y,'endpoint')))
    assert observed_diff<2e-6,observed_diff
    def rmse(a,b):
        return np.sqrt(np.square(a-b).mean(axis=1))
    def center(x):
        return x-x.mean(0,keepdims=True)
    errors,groups,comparisons=[],{},0
    seeds=report['seeds']
    for method in ('frozen','d0c0','d1c0','d0c1','d1c1'):
        tags=[method] if method=='frozen' else [f'{method}_{s}' for s in seeds]
        summaries,open_errors,direct_errors=[],[],[]
        for tag in tags:
            op,di=p[tag+'_open'],p[tag+'_direct']
            delta=op-p['decoded_origin']
            true=y-x
            cosine=np.sum(delta*true,1)/(np.linalg.norm(delta,axis=1)*np.linalg.norm(true,axis=1))
            vals=dict(mid_rmse=rmse(p[tag+'_mid'],m),open_rmse=rmse(op,y),direct_rmse=rmse(di,y),
                anchored_rmse=rmse(x+delta,y),change_cos=cosine,
                change_norm_ratio=np.linalg.norm(delta,axis=1)/np.linalg.norm(true,axis=1),
                composition_rmse=rmse(op,di),measured_restart=rmse(p[tag+'_restart'],y),
                swap_first=p[tag+'_swap_errors'].mean(1))
            scores={k:float(v.mean()) for k,v in vals.items()}
            for k,v in scores.items():
                errors.append(abs(v-report['scores'][tag][k]))
            comparisons+=len(scores)
            # Held-set centering is an evaluation-only decomposition of extra change between donors.
            scores['donor_specific_change_r2']=1-np.sum((center(true)-center(delta))**2)/np.sum(center(true)**2)
            summaries.append(scores)
            open_errors.append(vals['open_rmse'])
            direct_errors.append(vals['direct_rmse'])
        group_open=np.mean(open_errors,0)
        groups[method]=dict(means={k:float(np.mean([row[k] for row in summaries])) for k in summaries[0]},
            open_wins_over_same_direct=int(np.sum(group_open<np.mean(direct_errors,0))),
            open_wins_over_ridge=int(np.sum(group_open<rmse(p['ridge'],y))),
            open_rmse_seed_range=[min(row['open_rmse'] for row in summaries),max(row['open_rmse'] for row in summaries)])
    for k in ('ridge','training_mean'):
        errors.append(abs(rmse(p[k],y).mean()-report['baseline_rmse'][k]))
    assert max(errors)<2e-6, max(errors)
    return dict(held_donors=len(a),raw_target_max_difference=float(observed_diff),checks=comparisons+2,
        max_metric_difference=float(max(errors)),summary=groups,baseline_rmse=report['baseline_rmse'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('run','archive','checkpoint','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    args=cli.parse_args()
    result=check(args.run,args.archive,args.checkpoint)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
