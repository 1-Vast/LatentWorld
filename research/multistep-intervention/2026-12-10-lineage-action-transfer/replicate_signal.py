"""Decompose the observed lineage-by-drug mean-square into cross-replicate agreement and scatter."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import transfer


def decompose(reps, i, j):
    # Each row is an actual unordered drug comparison, each column a technical reading.
    a,b = np.triu_indices(reps.shape[1], 1)
    lineage_difference = reps[i]-reps[j]
    deltas = lineage_difference[a]-lineage_difference[b]
    square = np.mean(deltas.mean(axis=1)**2)
    second = np.mean((deltas[:,0]*deltas[:,1]+deltas[:,1]*deltas[:,2]+deltas[:,2]*deltas[:,0])/3)
    variance_of_mean = np.mean(deltas.var(axis=1,ddof=1)/3)
    np.testing.assert_allclose(square,second+variance_of_mean,rtol=0,atol=1e-12)
    return np.array([square,second,variance_of_mean])


def audit(d, forward):
    lineage, phase = d['lineage'],d['phase']
    unique = {}
    for _,test in transfer.folds(d,forward):
        for stage in np.unique(phase[test]):
            i,j = sorted(test[phase[test]==stage])
            unique[i,j] = decompose(d['replicates'], i, j)
    by_unit = defaultdict(list)
    for (i,j), measures in unique.items():
        for row in (i,j):
            by_unit[int(lineage[row]),int(phase[row])].append(measures)
    def macro(keys):
        by_line = defaultdict(list)
        for l,p in keys:
            by_line[l].append(np.mean(by_unit[l,p],axis=0))
        ms,cross,var = np.mean([np.mean(measures,axis=0) for measures in by_line.values()],axis=0)
        return dict(physical_lineages=len(by_line), observed_mean_square=float(ms),
                    cross_technical_product=float(cross), within_triplicate_scatter_of_mean=float(var),
                    cross_product_fraction=float(cross/ms), zero_prediction_rmse=float(np.sqrt(ms)))
    return dict(paired_lineage_stages=len(unique), all=macro(by_unit),
                per_stage={transfer.STAGES[p]:macro([key for key in by_unit if key[1]==p]) for p in sorted({p for _,p in by_unit})})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, required=True)
    args=cli.parse_args()
    with np.load(args.run/'populations.npz',allow_pickle=False) as d:
        assert d['replicates'].shape[-1] == 3
        small = {key:d[key] for key in ('lineage','phase','replicates')}
    source=json.loads((args.run/'summary.json').read_text())
    result={}
    for key,forward in [('leave_lineages_and_cycle',False),('past_only',True)]:
        out=audit(small,forward)
        np.testing.assert_allclose(out['all']['zero_prediction_rmse'],source[key]['scores']['prefix_mean']['lineage_by_action_rmse'])
        result[key]=out
    (args.run/'replicate_signal.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
