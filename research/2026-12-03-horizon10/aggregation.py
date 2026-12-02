"""Recompute group-balanced study/panel results from exported arrays, without model imports."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from verify import paired_interval, rmse_by_group, check_trace, load_split, check_details


METHODS = ['open', 'direct', 'same_direct', 'ridge', 'persistence', 'root_open',
           'root_direct', 'previous_tuned_direct']


def panel_result(folds, errors):
    all_scores, observed, universe = {}, set(), set()
    fold_reports = []
    activity = {branch: {'rounds': 0, 'active': 0, 'inactive': 0, 'accepted': 0, 'rejected': 0}
                for branch in ['open', 'direct']}
    for fold in folds:
        frozen = json.loads((fold/'frozen.json').read_text())
        roles = {k: set(map(str, v)) for k, v in frozen['roles'].items()}
        for left, right in itertools.combinations(['train', 'dev', 'test'], 2):
            if roles[left] & roles[right]:
                errors.append(f'{fold}: overlapping frozen {left}/{right}')
        current_universe = set.union(*roles.values())
        if universe and current_universe != universe:
            errors.append(f'{fold}: frozen group universe differs across folds')
        universe = current_universe
        with np.load(fold/'test.npz', allow_pickle=False) as data:
            groups, truth = data['groups'].astype(str), data['truth'].astype(float)
            labels = sorted(set(groups))
            if set(labels) != roles['test']:
                errors.append(f'{fold}: exported test groups do not equal frozen test roles')
            overlap = observed & set(labels)
            if overlap:
                errors.append(f'{fold}: test groups repeated across folds: {sorted(overlap)}')
            observed.update(labels)
            local = {}
            for name in data.files:
                if name in ['groups', 'truth', 'origin', 'middle', 'posterior', 'actual']:
                    continue
                pred = data[name]
                if pred.shape != truth.shape or not np.isfinite(pred).all():
                    errors.append(f'{fold}: invalid prediction {name}')
                    continue
                values = rmse_by_group(pred, truth, groups, labels)
                local[name] = {'macro': float(values.mean()), 'by_group': dict(zip(labels, values.tolist()))}
                destination = all_scores.setdefault(name, {})
                for group, value in zip(labels, values):
                    if group in destination:
                        errors.append(f'{fold}: duplicate metric group {name}/{group}; not pooled twice')
                    else:
                        destination[group] = float(value)
        for name in METHODS[:-1]:
            if name not in local:
                errors.append(f'{fold}: missing required comparator {name}')
        dev = load_split(fold/'dev.npz', errors)
        if dev and set(dev['_groups']) != roles['dev']:
            errors.append(f'{fold}: exported dev groups do not equal frozen dev roles')
        trace = json.loads((fold/'trace.json').read_text())
        decisions = check_trace(trace, dev, errors)
        with np.load(fold/'dev.npz', allow_pickle=False) as candidates:
            for branch in ['open', 'direct']:
                incumbent = candidates[f'root_{branch}']
                for i, record in enumerate(trace.get(branch, []), 1):
                    count = activity[branch]
                    count['rounds'] += 1
                    count['accepted' if record['accepted'] else 'rejected'] += 1
                    pred = candidates[f'{branch}_r{i:02d}']
                    change = float(np.max(np.abs(pred-incumbent)))
                    count['active' if change > 0 else 'inactive'] += 1
                    if not np.isclose(record.get('max_prediction_change', np.nan), change, rtol=1e-6, atol=1e-8):
                        errors.append(f'{fold}: trace {branch} round {i} activity mismatch')
                    if record['accepted']:
                        incumbent = pred
        details = json.loads((fold/'details.json').read_text())
        check_details(details, {'test': {'metrics': local}}, errors)
        fold_reports.append({'fold': fold.name, 'test_groups': labels, 'queries': len(groups),
                             'features': frozen['features'], 'metrics': local, 'decisions': decisions})
    if len(folds) > 1 and observed != universe:
        errors.append(f'{folds[0].parent}: outer test folds do not cover frozen group universe; missing={sorted(universe-observed)}')
    metrics = {name: {'macro': float(np.mean(list(values.values()))), 'by_group': values,
                      'independent_groups': len(values)} for name, values in all_scores.items()}
    comparisons = {}
    for left in ['open', 'direct']:
        for right in METHODS:
            if left == right or left not in all_scores or right not in all_scores:
                continue
            a, b = all_scores[left], all_scores[right]
            if set(a) != set(b):
                errors.append(f'{folds[0].parent}: comparator group coverage differs: {left}/{right}')
                continue
            labels = sorted(a)
            diff = np.array([a[g]-b[g] for g in labels])
            ci = paired_interval(diff)
            comparisons[f'{left} minus {right}'] = {
                'mean_difference': float(diff.mean()), 'paired_group_bootstrap_95ci': ci,
                'by_group_difference': dict(zip(labels, diff.tolist())),
                'wins': int((diff < 0).sum()), 'ties': int((diff == 0).sum()),
                'losses': int((diff > 0).sum()), 'groups': len(labels),
                'win_rate': float((diff < 0).mean()),
                'uncertain': len(labels) < 2 or ci[0] <= 0 <= ci[1]}
    return {'metrics': metrics, 'comparisons': comparisons, 'activity': activity,
            'folds': fold_reports, 'tested_groups': sorted(observed),
            'coverage': 'full frozen universe' if len(folds)>1 else 'predefined frozen test holdout',
            'independence': 'Equal-weight biological groups. Queries and folds are not additional independent trials.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    errors, panels = [], {}
    folders = sorted({p.parent for p in args.runs.rglob('fold*/test.npz')})
    grouped = {}
    for fold in folders:
        grouped.setdefault(fold.parent, []).append(fold)
    if not grouped:
        errors.append('No study/feature/fold*/test.npz exports found')
    for panel, folds in grouped.items():
        relative = panel.relative_to(args.runs)
        parts = relative.parts
        study = parts[0] if parts else panel.name
        feature = '/'.join(parts[1:]) if len(parts)>1 else 'default'
        panels.setdefault(study, {})[feature] = panel_result(folds, errors)
    result = {'passed': not errors, 'errors': errors, 'studies': panels,
              'metric': 'Per-query feature RMSE, then mean queries within biological group, then equal-weight groups.',
              'bootstrap': {'seed': 666, 'draws': 10000, 'unit': 'biological group', 'paired': True},
              'pooling': 'Each study and feature panel reported separately. No pooling of repeated subjects across panels or pooling of incomparable RNA scales across studies.',
              'precision': 'Unrounded binary64 results serialized as JSON numbers.'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'passed': not errors, 'errors': errors, 'out': str(args.out)}))
    raise SystemExit(0 if not errors else 1)


if __name__ == '__main__':
    main()
