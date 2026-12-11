"""Upper bounds on future RNA corrections allowed by the frozen eight-dimensional interface."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def least_change(tasks):
    # Each task gets equal total weight regardless of the number of measured genes.
    x=np.concatenate([op.T/np.sqrt(err.size) for op,err in tasks])
    y=np.concatenate([err/np.sqrt(err.size) for op,err in tasks])
    coef,_,rank,sv=np.linalg.lstsq(x,y,rcond=1e-10)
    residual=y-x@coef
    np.testing.assert_allclose(x.T@residual,0,atol=1e-9)
    np.testing.assert_allclose(y@y,(x@coef)@(x@coef)+residual@residual,rtol=1e-8,atol=1e-10)
    return coef,rank,float(sv[0]/sv[rank-1]) if rank else float('inf')


def summary(items):
    # First collapse each donor trajectory, then average trajectories inside culture.
    by=defaultdict(lambda:defaultdict(list))
    for pool,traj,e0,e1,rmse in items:
        by[pool][traj].append([e0,e1,rmse])
    per={g:np.mean([np.mean(v,axis=0) for v in tr.values()],axis=0) for g,tr in by.items()}
    orig,end,mean_rmse=np.mean(list(per.values()),axis=0)
    return dict(baseline_rmse=float(np.sqrt(orig)),rmse=float(np.sqrt(end)),mean_window_rmse=float(mean_rmse),
                fraction_of_blind_mse_removed=float(1-end/orig),pools=len(by),queries=len(items),
                by_pool={str(g):dict(rmse=float(np.sqrt(v[1])),fraction_removed=float(1-v[1]/v[0])) for g,v in per.items()})


def run(args):
    with np.load(args.run/'queries.npz',allow_pickle=False) as f:
        q={key:f[key] for key in ('query_parent','group_id','trajectory_id','split','horizon','study','studies',
                                  'truth','open_rna','transition','reader_slope','support','gene_half')}
    rows=np.flatnonzero(q['split']=='test')
    rr=q['truth']-q['open_rna']
    records=defaultdict(list)
    archive={}
    worst_resid=0.
    for parent in np.unique(q['query_parent'][rows]):
        group=rows[q['query_parent'][rows]==parent]
        first=group[q['horizon'][group]==1].item()
        study=q['study'][first]
        axes=q['support'][study] & (q['gene_half']>=0)
        ops={j:q['transition'][j]@q['reader_slope'] for j in group}
        for half in (0,1):
            train=axes & (q['gene_half']==half)
            score=axes & ~train
            def fit(indices,axis):
                return least_change([(ops[j][:,axis],rr[j,axis]) for j in indices])[0]
            joint=fit(group,score)
            best_a=fit(group,train)
            short_a=fit([first],train)
            for j in group:
                best=fit([j],score)
                candidates=dict(per_time_score_oracle=best,shared_score_oracle=joint,
                                shared_other_genes=best_a,short_other_genes=short_a,blind=np.zeros(8))
                for k,delta in candidates.items():
                    forecast_delta=delta@ops[j][:,score]
                    err=rr[j,score]-forecast_delta
                    mse=float(np.mean(err**2))
                    orig=float(np.mean(rr[j,score]**2))
                    remaining=float(np.mean((rr[j,score]-best@ops[j][:,score])**2))
                    # The unrepresentable residual is orthogonal to every attainable correction.
                    approximation=float(np.mean(((delta-best)@ops[j][:,score])**2))
                    worst_resid=max(worst_resid,abs(mse-remaining-approximation))
                    cohort=str(q['studies'][study])
                    records[cohort,half,int(q['horizon'][j]),k].append((q['group_id'][j],q['trajectory_id'][j],orig,mse,np.sqrt(mse)))
                    archive.setdefault(k,[]).append(delta)
                archive.setdefault('index',[]).append([j,half,parent])
    if worst_resid>1e-8:
        raise AssertionError(f'Oracle projection identity fails by {worst_resid}')
    data={'max_mse_decomposition_error':worst_resid,'estimand':'Test-outcome diagnostics for a frozen decoder; unavailable prospectively.',
          'by_task':{'/'.join(map(str,k)):summary(v) for k,v in records.items()}}
    args.out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(args.out/'oracle_states.npz',**{k:np.array(v) for k,v in archive.items()})
    (args.out/'reachable_summary.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
