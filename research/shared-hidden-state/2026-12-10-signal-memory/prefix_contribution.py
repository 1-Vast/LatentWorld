"""Test whether a full-integral reader needs the area accumulated before the common cut."""
import argparse
import json
from pathlib import Path

import numpy as np

import signal_flow as flow


def run(panel, main_run, out):
    date, condition, dose, stop, clock, signal, truth, *_ = flow.read_panel(panel)
    grid = np.arange(0., 1.125, .25)
    initial = np.empty((len(date), 3))
    for day in np.unique(date):
        for level in np.unique(dose[date == day]):
            group = np.flatnonzero((date == day) & (dose == level))
            history, _ = flow.pool_history(clock, signal, group, grid, 1., False)
            initial[group] = flow.memory(history, grid)
    summary = {}
    archive = {}
    with np.load(main_run/'weights.npz', allow_pickle=False) as weights, np.load(main_run/'predictions.npz', allow_pickle=False) as parent:
        for fold, day in enumerate(flow.DATES):
            prefix = f'f{fold}_'
            fit = weights[prefix+'train_rows']
            held = weights[prefix+'test_rows']
            assert np.all(date[fit] != day) and np.all(date[held] == day)
            w = weights[prefix+'condition_weights']
            field = weights[prefix+'field']
            path = np.stack([flow.walk(z, flow.TIME, v, h, field) for z,v,h in zip(initial, dose, stop)])
            pre = path[:,flow.CUT,1]
            post = path[:,-1,1]-pre
            predicted_pre = np.zeros_like(pre)
            for i,v in enumerate(dose):
                own_dose = fit[dose[fit] == v]
                if not len(own_dose):
                    raise ValueError('No training-date continuous reference for this dose')
                q = flow.balance(date[own_dose], stop[own_dose])
                predicted_pre[i] = q@pre[own_dose]
            indices = np.flatnonzero(parent['date'] == day)
            np.testing.assert_array_equal(parent['condition'][indices], condition[held])
            ends = {name:[] for name in ('full', 'suffix_only', 'training_dose_memory', 'linear_full', 'linear_suffix_fixed_reader')}
            for key, x in (('full',pre+post),('suffix_only',post),('training_dose_memory',predicted_pre+post),('linear_full',pre+post)):
                sorter = np.argsort(x[fit], kind='stable')
                knots = np.interp([.25,.5,.75], np.cumsum(w[sorter]), x[fit][sorter])
                features = flow.scalar_read(x,knots) if key != 'linear_full' else x[:,None]
                beta,bias = flow.fit_read(features[fit], truth[fit,1:], date[fit], w)
                ends[key] = features[held]@beta+bias
                archive[prefix+key+'_beta'] = beta
                archive[prefix+key+'_bias'] = bias
                archive[prefix+key+'_knots'] = knots if key != 'linear_full' else np.empty(0)
                if key == 'linear_full':
                    ends['linear_suffix_fixed_reader'] = post[held,None]@beta+bias
            np.testing.assert_allclose(ends['full'], parent['integral_endpoints'][indices,1:], atol=1e-10,rtol=0)
            id_to_row = {idx:j for j,idx in enumerate(held)}
            pairs = flow.pairs(held,dose,stop)
            a,b = np.array([(id_to_row[i],id_to_row[j]) for i,j in pairs]).T
            actual = truth[held[b],1:]-truth[held[a],1:]
            np.testing.assert_allclose(pre[held[a]],pre[held[b]],atol=0,rtol=0)
            errors = {k:flow.score(v[b]-v[a],actual,dose[held[a]])['dose_macro_rmse'] for k,v in ends.items()}
            linear_difference = (ends['linear_full'][b]-ends['linear_full'][a])-(ends['linear_suffix_fixed_reader'][b]-ends['linear_suffix_fixed_reader'][a])
            np.testing.assert_allclose(linear_difference,0,atol=1e-12,rtol=0)
            rows = parent['date'][parent['pair_early']] == day
            dp = parent['integral_delta_cut_jacobian'][rows,1:,1]
            summary[day] = dict(pairs=len(pairs), branch_rmse=errors, nonzero_area_derivative=(abs(dp)>1e-10).sum(axis=0).tolist(),
                                training_dose_memory_max_deviation=float(abs(predicted_pre[held]-pre[held]).max()),
                                fixed_linear_memory_removal_max_abs=float(np.max(abs(linear_difference))))
            for key,value in ends.items():
                archive[prefix+key+'_held_endpoints'] = value
            archive.update({prefix+'start_area':pre, prefix+'post_area':post, prefix+'train_dose_area':predicted_pre,
                            prefix+'held':held,prefix+'train':fit,prefix+'pairs':np.stack((held[a],held[b]))})
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'prefix_results.npz', **archive)
    (out/'prefix_summary.json').write_text(json.dumps(dict(markers=flow.MARKERS[1:], dates=summary),indent=2)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('panel','run','out'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    run(args.panel,args.run,args.out)
