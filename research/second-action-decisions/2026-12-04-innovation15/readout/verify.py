"""Re-score pairwise interactions directly in drug-pair space and check frozen replay."""
import hashlib
import json
from pathlib import Path

import numpy as np


def output(p):
    eq = np.isclose(p,p.max(1)[:,None],atol=1.e-10,rtol=0)
    return eq/eq.sum(1)[:,None]


def avg(v,ids,stage):
    return np.mean([np.mean([v[(ids==g)&(stage==s)].mean() for s in np.unique(stage[ids==g])]) for g in np.unique(ids)])


def check(tag):
    first=Path('results');second=Path('replay')
    summary=json.loads((first/(tag+'-scores.json')).read_text())
    assert (first/(tag+'-scores.json')).read_bytes()==(second/(tag+'-scores.json')).read_bytes()
    model_arrays=0
    for f in first.glob(tag+'*.npz'):
        with np.load(f) as a,np.load(second/f.name) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:
                np.testing.assert_array_equal(a[k],b[k]);model_arrays+=1
    with np.load(first/(tag+'.npz')) as dd: data=dict(dd)
    y,ids,stage=data['truth'],data['ids'],data['stage']
    a,b=np.triu_indices(y.shape[1],1)
    scores={};maxerr=0.
    for n,row in summary['metrics'].items():
        p=data[n]
        cost=y.max(1)-(output(p)*y).sum(1)
        contrast=(p[:,a]-p[:,b])-(y[:,a]-y[:,b])
        sq=((contrast[::2]-contrast[1::2])**2).mean(1)
        value=[float(avg(cost,ids,stage)),float(np.sqrt(avg(np.repeat(sq,2),ids,stage)))]
        maxerr=max(maxerr,abs(value[0]-row['regret']),abs(value[1]-row['interaction_rmse']))
        scores[n]=value
    assert maxerr<1.e-10
    def changed(p,q):
        return int((output(data[p])!=output(data[q])).any(1).sum())
    stages={}
    for s in np.unique(stage):
        keep=stage==s
        stages[s]={'rows':int(keep.sum()),'own_vs_skip_changed':int((output(data['R15'])[keep]!=output(data['common'])[keep]).any(1).sum())}
    rounds={}
    for r in range(9,16):
        k=f'R{r:02d}'
        active=sum(f['rule'][k][1]>0 for f in summary['fold_selection'].values())
        prev=f'R{r-1:02d}' if r>9 else 'common'
        rounds[k]={'selected_nonzero_folds':int(active),'folds':len(summary['fold_selection']),'regret':scores[k][0],
                   'interaction_rmse':scores[k][1],'unit_gain_regret':scores[k+'_unit'][0],
                   'unit_gain_interaction_rmse':scores[k+'_unit'][1],'vs_skip_choice_changes':changed(k,'common'),
                   'vs_predicted_swap_choice_changes':changed(k,k+'_swap'),'vs_previous_choice_changes':changed(k,prev),
                   'unit_gain_max_change_over_previous':float(abs(data[k+'_unit']-data[prev+'_unit' if r>9 else prev]).max()),
                   'unit_gain_choice_changes_over_previous':changed(k+'_unit',prev+'_unit' if r>9 else prev)}
    reachable=data['reach15'];basevalue=(output(data['common'])*y).sum(1)
    best=np.max(np.where(reachable,y,-np.inf),axis=1)
    bounds={'can_improve_over_common':int((best>basevalue+1.e-10).sum()),'best_regret':float(avg(y.max(1)-best,ids,stage)),
            'number_reachable_histogram':{str(i):int((reachable.sum(1)==i).sum()) for i in np.unique(reachable.sum(1))}}
    # Independently solve all intersections of projected utilities along the scalar gain.
    for base,delta,row in zip(data['common'],data['R15_unit']-data['common'],reachable):
        ds=delta[a]-delta[b];cut=np.divide(base[b]-base[a],ds,out=np.full_like(ds,np.nan),where=abs(ds)>1.e-12)
        cut=np.unique(np.r_[0.,4.,cut[(cut>=0)&(cut<=4)]])
        probe=np.r_[cut,(cut[1:]+cut[:-1])*.5]
        val=base[None]+probe[:,None]*delta
        confident=np.isclose(val,val.max(1)[:,None],rtol=0,atol=1.e-10).any(0)
        np.testing.assert_array_equal(confident,row)
    return {'independent_lineages':summary['independent'],'unique_menus':summary['unique_menus'],'fold_records':len(y),
            'metric_pairs_recomputed':len(scores),'max_score_error':maxerr,'repeated_weight_or_prediction_arrays':model_arrays,
            'test_label_replacement_shift_in_first_outer_fold':summary['poison_max'],
            'scores_regret_then_interaction_rmse':scores,'rounds':rounds,'reachable':bounds,'stages':stages,
            'unit_R15_vs_restart_changes':changed('R15_unit','restart_unit'),
            'unit_restart_vs_measured_swap_changes':changed('restart_unit','restart_swap_unit'),
            'selected_restart_vs_measured_swap_changes':changed('restart','restart_swap'),
            'selected_personal_minus_swapped_prediction_max':float(abs(data['R15']-data['R15_swap']).max()),
            'model_choice_counts':{'predicted':int(len(np.unique(np.argmax(data['R15'],axis=1)))),
                                   'restart':int(len(np.unique(np.argmax(data['restart'],axis=1)))),
                                   'common':int(len(np.unique(np.argmax(data['common'],axis=1))))},
            'score_sha256':hashlib.sha256((first/(tag+'-scores.json')).read_bytes()).hexdigest()}


if __name__=='__main__':
    out={tag:check(tag) for tag in ('CHLA9','A673','Busch')}
    Path('verification.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print({k:[v['max_score_error'],v['repeated_weight_or_prediction_arrays']] for k,v in out.items()})
