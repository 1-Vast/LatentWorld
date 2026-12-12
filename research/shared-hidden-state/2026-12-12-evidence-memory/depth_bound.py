"""Stage one uses only the compressed observation. Stage two verifies it against hidden cell values."""
from pathlib import Path
import sys

import numpy as np

from sources import sha,write
from ustat_extension import interval,oracle,prepare

ROOT=Path('studies/udepth')
DATA=('Cuomo','GSE305370')


def solve(name):
    d=np.load(ROOT/(name+'_query.npz'))
    q=d['q4']
    rules=d['rules']
    knots=d['knots']
    k=len(rules)
    n,w=q.shape[:2]
    output={}
    maximum=-1.
    for seed in range(k):
        for j in range(w):
            plan=prepare(rules[seed,j],knots[j])
            for i in range(n):
                result=interval(q[i,j],plan)
                for key,value in result.items():
                    if key not in output:
                        output[key]=np.zeros((k,n,w))
                    output[key][seed,i,j]=value
                if result['width']>maximum:
                    maximum=result['width']
                    witness=dict(seed_index=seed,row=i,gene=j,proof=interval(q[i,j],plan,witness=True))
        print(name,seed,output['width'][:seed+1].max(),flush=True)
    write(ROOT/(name+'_witness.json'),witness)
    np.savez_compressed(ROOT/(name+'_interval.npz'),**output)


def verify(name):
    d=np.load(ROOT/(name+'_query.npz'))
    a=np.load(ROOT/(name+'_score.npz'))
    b=np.load(ROOT/(name+'_interval.npz'))
    p,knots,rules=a['p'],d['knots'],d['rules']
    q=d['q4']
    value=np.zeros_like(b['lower'])
    deviation=0.
    for seed in range(len(rules)):
        for j in range(q.shape[1]):
            plan=prepare(rules[seed,j],knots[j])
            for i in range(len(q)):
                r=oracle(p[i,j],plan)
                value[seed,i,j]=r['exact']
                deviation=max(deviation,float(abs(q[i,j]-r['q4']).max()))
    error=np.maximum(value-b['upper'],b['lower']-value)
    assert deviation<1.e-11 and error.max()<=1.e-8
    assert b['dual_violation'].max()<=1.e-10
    approx=float(abs(b['truncated']-a['rollout'][:,:,-1]).max())
    plug=float(abs(b['plugin']-a['plugin']).max())
    assert approx<1.e-5 and plug<1.e-10
    assert (abs(value-b['truncated'])-b['truncation_bound']).max()<1.e-8
    np.save(ROOT/(name+'_oracle.npy'),value)
    unit=a['unit']
    def macro(x):
        rows=np.sqrt(np.square(x).mean(-1))
        return float(np.mean([rows[:,unit==v].mean() for v in np.unique(unit)]))
    def stats(x):
        return dict(mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)),
                    maximum=float(x.max()))
    output=dict(cases=value.size,donors=len(set(unit)),paths=len(unit),q4_delta=deviation,
          truncation_delta=approx,plugin_delta=plug,undercoverage=int((error>1.e-8).sum()),
          mean_mass_bound=float(b['mass_bound'].mean()),width=stats(b['width']),
          active=stats(b['active_counts']),single_fraction=float(b['unique_solution'].mean()),
          narrow_fraction=float((b['width']<1.e-9).mean()),omitted=float(b['omitted_mass'].mean()),
          dual_gap=float(b['dual_gap'].max()),primal_residual=float(b['primal_residual'].max()),
          retained_error=stats(abs(b['truncated']-value)),midpoint_error=stats(abs(b['midpoint']-value)),
          plugin_error=stats(abs(b['plugin']-value)),truncation_bound=stats(b['truncation_bound']),
          seed_sd=stats(value.std(0)),observed_absolute=stats(abs(value-a['targets'][:,-1])),
          predictions=sha(ROOT/(name+'_interval.npz')))
    output['observed_by_depth']=[dict(depth=j+1,shared=macro(a['rollout'][:,:,j]-a['targets'][:,j]),
           persistence=macro((a['origin']-a['targets'][:,j])[None])) for j in range(3)]
    preds=dict(truncated=b['truncated'],midpoint=b['midpoint'],full=value,plugin=b['plugin'],
               collapsed=a['collapsed'],one_step=a['single'],origin=a['origin'][None])
    output['measured']={k:macro(v-a['targets'][:,-1]) for k,v in preds.items()}
    print(name,output['measured'],output['width'],output['narrow_fraction'],flush=True)
    return output


if __name__=='__main__':
    if sys.argv[1]=='solve':
        for source in DATA:
            solve(source)
    else:
        assert sys.argv[1]=='verify'
        write('evidence/depth_verification.json',{source:verify(source) for source in DATA})
