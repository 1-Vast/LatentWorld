"""Independent read-only comparison of the archived forecasts, folds, and gene axes."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def distribution(runs, sources):
    result = {}
    for name in ("cuomo", "jerber"):
        report = json.loads((runs / f"{name}.json").read_text())
        panel = np.load(sources / f"{name}.npz", allow_pickle=False)
        errors, visited, batches = [], [], []
        subject_folds = Counter()
        for f in range(5):
            with np.load(runs / f"{name}-{f}.npz", allow_pickle=False) as fold:
                train, valid, test = [fold[k] for k in ("train", "valid", "test")]
                for k, idx in zip(("train", "val", "test"), (train, valid, test)):
                    np.testing.assert_array_equal(idx, panel[f"{k}_{f}"])
                for key in ("donor", "culture"):
                    groups = [set(panel[key][idx]) for idx in (train, valid, test)]
                    assert all(groups[a].isdisjoint(groups[b]) for a,b in ((0,1),(0,2),(1,2)))
                visited.extend(test)
                subject_folds.update(set(panel['donor'][test]))
                batches.extend(set(panel['culture'][test]))
                for k in ("route0","route1"):
                    assert np.all(fold[k] >= 0)
                    np.testing.assert_allclose(fold[k].sum(1), 1, atol=1e-12)
                ref = fold['ref'][-1]
                for key in (k for k in fold.files if k.startswith('end_')):
                    s = fold[key]
                    pred = (s[:, :, 1:] + s[:, :, :1]*ref).sum(1)
                    for g in set(panel['culture'][test]):
                        take = panel['culture'][test] == g
                        rmse = float(np.mean((pred[take]-panel['full'][test[take],-1])**2)**.5)
                        errors.append(abs(rmse - report['groups'][str(g)][key[4:]]))
        assert sorted(visited) == list(range(len(panel['donor']))) and len(set(batches)) == len(batches)
        result[name] = dict(trajectories=len(visited), cultures=len(batches), donors=len(subject_folds),
            donors_in_multiple_test_folds=sum(n>1 for n in subject_folds.values()),
            genes=len(set(panel['genes'])), within_fold_role_intersection=0,
            checked_culture_scores=len(errors), maximum_difference=max(errors))
    return result


def prospective(runs, sources):
    report = json.loads((runs/'summary.json').read_text())
    result = {}
    for name, scores in report.items():
        raw = np.load(sources / f'{name}.npz', allow_pickle=True)
        x, ids, genes = raw['x'], raw['groups'].astype(str), raw['genes'].astype(str)
        checks, checked_scores, visited, gene_sets = [], [], [], []
        for fitted in sorted(runs.glob(f'{name}-*-fit.npz')):
            with np.load(fitted, allow_pickle=False) as fit:
                train = np.flatnonzero(np.isin(ids,fit['train']))
                test_ids = set(ids)-set(fit['train'])
                visited += list(test_ids)
                # Accumulate in blocks to keep rat whole-transcriptome memory bounded.
                var = np.concatenate([np.var(x[train,:,j:j+1024],axis=(0,1),dtype='float64')
                    for j in range(0,x.shape[2],1024)])
                sel = np.argsort(-var, kind='stable')[:64]
                np.testing.assert_array_equal(fit['genes'], genes[sel])
                gene_sets.append(set(genes[sel]))
            for h in (2,3):
                record = np.load(fitted.with_name(fitted.name.replace('fit.npz',f'{h}.npz')))
                assert set(record['ids']) == test_ids
                for uid in test_ids:
                    uq, = np.flatnonzero(ids==uid)
                    take = record['ids']==uid
                    stage = record['phase'][take]
                    true = x[uq,stage+h][:,sel].astype(float)
                    np.testing.assert_array_equal(record['truth'][take],true)
                    for method, s in scores[str(24*h)].items():
                        mse = np.mean((record[method][take]-true)**2)
                        checks.append(abs(float(mse) - s['source_mse'][uid]))
        assert set(visited) == set(ids) and len(visited) == len(set(visited))
        for methods in scores.values():
            for name_m, row in methods.items():
                m = row['source_mse']
                ref = methods['candidate']['source_mse']
                checked_scores.append(abs(float(np.mean(list(m.values()))**.5)-row['rmse']))
                assert sum(ref[k]<v for k,v in m.items()) == row['wins_over_method']
        result[name] = dict(sources=len(ids), genes=64, common_genes_across_folds=len(set.intersection(*gene_sets)),
            duplicate_test_sources=0, checked_individual_mse=len(checks), max_individual_difference=max(checks),
            checked_overall_scores=len(checked_scores), max_overall_difference=max(checked_scores))
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    for key in ('distribution_run','distribution_source','update_run','update_source'):
        parser.add_argument(key, type=Path)
    args=parser.parse_args()
    print(json.dumps({'distribution':distribution(args.distribution_run,args.distribution_source),
        'update':prospective(args.update_run,args.update_source)}, indent=2))
