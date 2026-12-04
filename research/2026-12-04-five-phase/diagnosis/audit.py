"""Recompute representation and scarcity scores from sealed predictions and actual targets."""
import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from src.world.trajectory_evaluation import _branch_pairs, _population_interaction


def verify_features(root):
    original=json.loads((root/'representation.json').read_text())
    results={}
    for tag in ('cuomo','jerber'):
        a=np.load(root/(tag+'.npz')); results[tag]={}
        for name in original[tag]['scores']:
            per_person=defaultdict(list)
            for k in sorted(k for k in a.files if k.startswith('test_')):
                fold=k.split('_')[1]; train=a['train_'+fold];test=a[k]
                y=a['Y'][train]
                if name=='common':
                    est=np.broadcast_to(y.mean(0),a['Y'][test].shape)
                else:
                    feat=a[name]; c=feat[train].mean(0); sd=feat[train].std(0)
                    z=(feat-c)/np.where(sd>1.e-5,sd,1)
                    u,s,v=np.linalg.svd(z[train],full_matrices=False)
                    # Equivalent primal solution, independent of the original kernel solve.
                    coef=v.T@((s/(s*s+feat.shape[1]))[:,None]*(u.T@(y-y.mean(0))))
                    est=z[test]@coef+y.mean(0)
                delta=float(np.max(abs(est-a[f'p_{fold}_{name}'])))
                assert delta<1e-7
                for donor,rows in zip(a['D'][test],(a['Y'][test]-est)**2):
                    per_person[donor].append(float(np.sqrt(rows.mean())))
            mean=float(np.mean([np.mean(r) for r in per_person.values()]))
            assert abs(mean-original[tag]['scores'][name])<1.e-8
            results[tag][name]=mean
    return results


def audit(root,original):
    raw=np.load(original/'cells.npz')
    modes=['full','random64','random32','grouped64','grouped32','noise']
    methods=['state','both','sso','joint','maskfit','ridge','geomed']
    values=defaultdict(lambda: defaultdict(list))
    max_core=0.; checked=0
    for fold in range(5):
        a=np.load(root/f'fold-{fold}.npz'); t=a['test']; y=a['truth']
        np.testing.assert_allclose(y,raw['target'][t,3]-raw['target'][t,4],atol=0,rtol=0)
        for mode,method in itertools.product(modes,methods):
            masks=[mode+'_'+str(s) for s in (241,311,487)] if mode in ('random64','random32','noise') else [mode]
            observations=[]
            for m,seed in itertools.product(masks,(71,103)):
                key=method if method=='geomed' else ('ridge_'+m if method=='ridge' else f'{method}_{seed}_{m}')
                p=a[key];e=(p-y).astype(np.float64)
                differences=e[:,None]-e[None]
                by_clone=np.sqrt(np.mean(differences**2,axis=2)).sum(1)/(len(t)-1)
                baseline=y[:,None].astype(np.float64)-y[None]
                zero=float(np.sqrt(np.mean(baseline**2,axis=2)).sum()/(len(t)*(len(t)-1)))
                # Exercise the released grouping code directly on canonically ordered branches.
                # Use a zero anchor arm: pairwise differences recover the original two-arm contrast.
                records=[]
                for ident,truth,estimate in zip(t,y,p):
                    pop=str(ident)
                    for arm in (0,1):
                        records.append(dict(group=pop,start_id=pop,start_signature=pop,context=(),origin_clock=(),
                            target_id=pop+'-'+str(arm),backgrounds=('cult','cult'),durations=(48.,48.),
                            schedule=(arm,arm),panel=np.ones(y.shape[1],bool),
                            truth=truth if arm==0 else np.zeros_like(truth),
                            prediction=estimate if arm==0 else np.zeros_like(estimate)))
                core=_population_interaction(_branch_pairs(records))
                max_core=max(max_core,abs(core['open_rmse']-by_clone.mean()),abs(core['zero_interaction_rmse']-zero))
                assert core['group_pair_protocols']==len(t)*(len(t)-1)//2
                observations.append(np.stack([np.sqrt(np.mean(e**2,axis=1)),by_clone],1));checked+=1
            values[mode][method].append(np.mean(observations,axis=0))
    rng=np.random.default_rng(321)
    summary={}; contrast={}
    for mode in modes:
        summary[mode]={}
        for method in methods:
            data=np.concatenate(values[mode][method],axis=0)
            assert len(data)==44
            summary[mode][method]=dict(branch=float(data[:,0].mean()),interaction=float(data[:,1].mean()))
        delta=np.concatenate(values[mode]['maskfit'])[:,0]-np.concatenate(values[mode]['state'])[:,0]
        boot=delta[rng.integers(0,len(delta),(5000,len(delta)))].mean(1)
        contrast[mode]=dict(delta=float(delta.mean()),win=int((delta<0).sum()),ci95=np.quantile(boot,[.025,.975]).tolist())
    assert max_core<1e-6
    return dict(scores=summary,mask_training_minus_original=contrast,core_checks=checked,core_max_error=max_core,
                n_clones=44,source='Independent reconstruct from raw observed D6 endpoint arrays and retained predictions.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path); parser.add_argument('original',type=Path)
    args=parser.parse_args()
    rep=verify_features(args.out); summary=audit(args.out,args.original)
    (args.out/'observation.json').write_text(json.dumps(summary,indent=2))
    (args.out/'representation-replay.json').write_text(json.dumps(rep,indent=2))
    print('core comparisons',summary['core_checks'],summary['core_max_error'])
