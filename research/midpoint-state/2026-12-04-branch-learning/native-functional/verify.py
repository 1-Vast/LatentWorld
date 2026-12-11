"""Compare the public scoring routine against explicit drug-pair differences and raw inputs."""
from pathlib import Path
from itertools import combinations
import json
import sys
import numpy as np

parent=Path('/root/autodl-tmp/lcw_branch_function_20261204.WfLjz3')
sys.path.insert(0,str(parent))
from score import assess


def hierarchical(values,ids,st):
    means=[]
    for name in sorted(set(ids)):
        ix=ids==name
        means.append(np.mean([values[ix&(st==k)].mean() for k in np.unique(st[ix])]))
    return float(np.mean(means))


def check(tag,folder):
    d=np.load(folder/(tag+'.npz'))
    raw=np.load(Path(tag+'-input.npz'))
    index=d['row']; ids=d['ids']; stage=d['stage']; y=d['truth']
    np.testing.assert_equal(y,np.nanmean(raw['rep'],axis=-1)[index])
    assert np.array_equal(raw['ids'][index],ids) and np.array_equal(raw['stage'][index],stage)
    assert np.array_equal(d['partner'],index.reshape(-1,2)[:,::-1].ravel())
    assert (ids[::2]!=ids[1::2]).all() and (stage[::2]==stage[1::2]).all()
    assert np.array_equal(d['actions'],raw['actions'])
    pair_i,pair_j=np.triu_indices(y.shape[1],1)
    results={}; maxdiff=0; count=0
    for key in d.files:
        if key not in ('ridge','common') and all(token not in key for token in ('_open_','_skip_','_swap_','_restart_')):
            continue
        p=d[key]
        metrics,per=assess(p,y,d['rep'],ids,stage,index,d['partner'])
        error=(p.astype(float)-y)
        diff=error[:,pair_i]-error[:,pair_j]
        err1=diff**2
        err2=(diff[::2]-diff[1::2])**2
        sel=np.isclose(p,p.max(1,keepdims=True),atol=1e-10,rtol=0.)
        cost=y.max(1)-(y*sel).sum(1)/sel.sum(1)
        direct=dict(contrast_rmse=hierarchical(err1.mean(1),ids,stage)**.5,
                    interaction_rmse=hierarchical(np.repeat(err2.mean(1),2),ids,stage)**.5,
                    regret=hierarchical(cost,ids,stage))
        rep=d['rep']
        def top(a):
            hits=np.isclose(a,np.max(a),rtol=0,atol=1e-10)
            return np.flatnonzero(hits)[0] if hits.sum()==1 else -1
        eligible=correct=0
        for i in range(0,len(y),2):
            arms=[]
            for j in (i,i+1):
                ballots=[top(rep[j,:,r]) for r in range(rep.shape[2])]
                arms.append(ballots[0] if len(set(ballots))==1 and ballots[0]>=0 else -1)
            if min(arms)<0 or arms[0]==arms[1]: continue
            eligible+=1
            correct+=int(sel[i,arms[0]] and sel[i].sum()==1 and sel[i+1,arms[1]] and sel[i+1].sum()==1)
        assert (eligible,correct)==(metrics['distinct_stable_pairs'],metrics['both_hits'])
        for metric in direct:
            diff_metric=abs(direct[metric]-metrics[metric])
            assert diff_metric<1e-6,(tag,key,metric,diff_metric)
            maxdiff=max(maxdiff,diff_metric);count+=1
        results[key]=dict(scores=metrics,per=per)
    variants=['endpoint_open','branch_open','direct_open','branch_skip','branch_swap','branch_restart','branch_restart_swap']
    means={k:results[k]['scores'] for k in ('ridge','common')}
    for k in variants:
        each=[results[k+'_'+str(seed)]['scores'] for seed in (341,342)]
        means[k]={m:np.mean([v[m] for v in each]).item() for m in each[0]}
    pred_rna={arm:float(np.mean([hierarchical(np.mean((d[f'{arm}_rna_{s}']-d[f'{arm}_rna_truth_{s}'])**2,1),
                  ids,stage)**.5 for s in (341,342)])) for arm in ('endpoint','branch','direct')}
    grad=json.loads((folder/(tag+'-fit.json')).read_text())['traces']
    gr=[v['first_state_gradient'] for v in grad if v['first_state_gradient'] is not None]
    gpoison=[v['poison'] for v in grad if v['poison'] is not None]
    assert gpoison==[0] and min(gr)>0
    details=dict(methods=results,mean=means,midpoint_rmse=pred_rna,
        independently_rescored=count,maximum_score_difference=maxdiff,
        first_state_gradient_range=[min(gr),max(gr)],first_state_nonzero_fits=len(gr),holdout_poison=gpoison)
    (folder/(tag+'-scores.json')).write_text(json.dumps(details,indent=2))
    checks=dict(tag=tag,means=means,midpoint_rmse=pred_rna,independent_checks=count,
        max_score_difference=maxdiff,first_state_gradient_range=[min(gr),max(gr)],
        first_state_nonzero_fits=len(gr),holdout_poison=gpoison,
        units=len(np.unique(ids)),menus=len(np.unique(index)),test_fold_menus=len(index),
        folds=len(np.unique(d['fold'])),actions=y.shape[1])
    print(tag, means,flush=True)
    return checks

if __name__=='__main__':
    out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('out')
    tags=sys.argv[2:] or ['CHLA9','A673']
    res={k:check(k,out) for k in tags}
    (out/'summary.json').write_text(json.dumps(res,indent=2))
