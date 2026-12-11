"""Independent, read-only verification of one study's exported predictions.

Usage: python verify.py --run STUDY_DIR --out RECEIPT.json
Only numpy and the Python standard library are required. No model code is imported.
"""
import argparse
import json
from pathlib import Path

import numpy as np


REQUIRED = ('actual posterior open direct same_direct root_open root_direct '
            'persistence reference oracle restart sham').split()
SEED = 666
N_BOOT = 10000


def posterior_checks(arrays, groups, labels, errors, split):
    if 'actual' not in arrays or 'posterior' not in arrays:
        return {}
    actual, posterior = arrays['actual'], np.asarray(arrays['posterior'], dtype=float)
    if actual.shape != (len(groups),) or posterior.ndim != 2 or len(posterior) != len(groups) or posterior.shape[1] < 1:
        errors.append(f'{split}: actual must be [query], posterior [query, candidate]')
        return {}
    if not np.isfinite(actual).all() or not np.equal(actual, np.floor(actual)).all():
        errors.append(f'{split}: actual labels must be finite integers')
        return {}
    actual = actual.astype(int)
    if np.any(actual < 0) or np.any(actual >= posterior.shape[1]):
        errors.append(f'{split}: actual labels outside posterior candidate range')
        return {}
    if not np.isfinite(posterior).all() or np.any(posterior < 0) or np.any(posterior > 1):
        errors.append(f'{split}: posterior must be finite probabilities in [0,1]')
        return {}
    if not np.allclose(posterior.sum(axis=1), 1, rtol=1e-6, atol=1e-8):
        errors.append(f'{split}: posterior rows do not sum to one')
    support = posterior > 0
    size = support.sum(axis=1)
    mass = posterior[np.arange(len(groups)), actual]
    target = np.eye(posterior.shape[1])[actual]
    brier = np.sum((posterior - target)**2, axis=1)
    correct = posterior.argmax(axis=1) == actual
    values = {'true_start_mass': mass, 'brier_sum_over_candidates': brier,
              'argmax_accuracy': correct.astype(float), 'true_in_support': (mass > 0).astype(float),
              'support_size': size.astype(float)}
    summaries = {}
    for name, value in values.items():
        by = {g: float(value[groups == g].mean()) for g in labels}
        summaries[name] = {'macro': float(np.mean(list(by.values()))), 'by_group': by}
    strata = {}
    for name, mask in {'single_candidate': size == 1,
                       'multiple_candidates_true_supported': (size > 1) & (mass > 0),
                       'multiple_candidates_argmax_correct': (size > 1) & correct,
                       'multiple_candidates_unresolved': (size > 1) & ~correct,
                       'true_outside_support': mass == 0}.items():
        strata[name] = {'queries': int(mask.sum()),
                       'groups': {g: int(np.sum(mask & (groups == g))) for g in labels if np.any(mask & (groups == g))},
                       'query_indices': np.flatnonzero(mask).tolist()}
    return {'candidate_count': posterior.shape[1], 'metrics': summaries, 'strata': strata,
            'query_true_mass': mass.tolist(), 'query_brier': brier.tolist(),
            'query_support_size': size.tolist(),
            'interpretation': 'Nonzero support is literal exported probability >0. Argmax correct is retrospective localization, not proof of prospective certainty. Strata share groups and are not independent trials.'}


def rmse_by_group(pred, truth, groups, labels):
    squared = (pred - truth) ** 2
    query_rmse = np.sqrt(np.mean(squared.reshape(len(truth), -1), axis=1))
    return np.array([query_rmse[groups == label].mean() for label in labels])


def paired_interval(diff):
    # Every resampled unit is an independent biological group, never a cell/query.
    rng = np.random.default_rng(SEED)
    values = np.empty(N_BOOT)
    for start in range(0, N_BOOT, 500):
        idx = rng.integers(0, len(diff), size=(min(500, N_BOOT-start), len(diff)))
        values[start:start+len(idx)] = diff[idx].mean(axis=1)
    return [float(x) for x in np.quantile(values, [.025, .975])]


def load_split(path, errors):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    for key in ['groups', 'truth', 'origin', 'middle'] + REQUIRED:
        if key not in arrays:
            errors.append(f'{path.name}: missing {key}')
    if not all(key in arrays for key in ['groups', 'truth']):
        return None
    truth = np.asarray(arrays['truth'], dtype=float)
    groups = arrays['groups'].astype(str)
    if truth.ndim < 2 or groups.ndim != 1 or len(groups) != len(truth):
        errors.append(f'{path.name}: truth must be [query, feature...] and groups [query]')
        return None
    if not np.isfinite(truth).all():
        errors.append(f'{path.name}: nonfinite truth')
    for key in ['origin', 'middle']:
        if key in arrays and (arrays[key].shape != truth.shape or not np.isfinite(arrays[key]).all()):
            errors.append(f'{path.name}: {key} must be finite measured RNA with truth shape')
    labels = sorted(set(groups.tolist()))
    metrics = {}
    predictions = {}
    for name, arr in arrays.items():
        if name in ['groups', 'truth', 'origin', 'middle', 'actual', 'posterior']:
            continue
        if arr.shape != truth.shape:
            errors.append(f'{path.name}: {name} shape {arr.shape} differs from truth {truth.shape}')
            continue
        pred = np.asarray(arr, dtype=float)
        if not np.isfinite(pred).all():
            errors.append(f'{path.name}: nonfinite {name}')
            continue
        scores = rmse_by_group(pred, truth, groups, labels)
        metrics[name] = {'macro': float(scores.mean()),
                         'by_group': dict(zip(labels, scores.tolist()))}
        predictions[name] = pred
    comparisons = {}
    for name in metrics:
        for baseline in ['persistence', 'reference', 'same_direct', 'root_open', 'root_direct', 'oracle', 'restart', 'sham', 'open', 'direct']:
            if name == baseline or baseline not in metrics:
                continue
            diff = np.array([metrics[name]['by_group'][g] - metrics[baseline]['by_group'][g] for g in labels])
            interval = paired_interval(diff)
            comparisons[f'{name} minus {baseline}'] = {
                'macro_difference': float(diff.mean()), 'paired_group_bootstrap_95ci': interval,
                'difference_uncertain': len(labels) < 2 or interval[0] <= 0 <= interval[1],
                'group_win_rate': float(np.mean(diff < 0)), 'group_tie_rate': float(np.mean(diff == 0)),
                'independent_group_count': len(labels),
                'ci_informative': len(labels) >= 2}
    equality = []
    names = sorted(predictions)
    for i, left in enumerate(names):
        for right in names[i+1:]:
            if np.array_equal(predictions[left], predictions[right]):
                equality.append([left, right])
    return {'query_count': len(truth), 'independent_group_count': len(labels),
            'queries_by_group': {g: int(np.sum(groups == g)) for g in labels},
            'feature_shape': list(truth.shape[1:]), 'metrics': metrics,
            'comparisons': comparisons, 'identical_predictions': equality,
            'posterior_diagnostics': posterior_checks(arrays, groups, labels, errors, path.name),
            '_groups': groups, '_truth': truth}


def check_details(details, splits, errors):
    checks = []
    # Accept split-keyed exports, or a single test details object.
    for split, computed in splits.items():
        declared = details.get(split, details if split == 'test' else {})
        if not declared:
            continue
        if 'metrics' not in declared:
            errors.append(f'details {split}: missing metrics')
            continue
        for name, metric in declared['metrics'].items():
            if name not in computed['metrics']:
                errors.append(f'details {split}: unknown method {name}')
                continue
            expected = computed['metrics'][name]
            ok = np.isclose(metric.get('macro', np.nan), expected['macro'], rtol=1e-6, atol=1e-8)
            stated = metric.get('by_group', {})
            if isinstance(stated, list):
                stated = dict(zip(sorted(expected['by_group']), stated))
            ok = bool(ok and set(stated) == set(expected['by_group']) and
                      all(np.isclose(stated[g], value, rtol=1e-6, atol=1e-8)
                          for g, value in expected['by_group'].items()))
            checks.append({'split': split, 'method': name, 'matches': ok})
            if not ok:
                errors.append(f'details {split}: metric mismatch for {name}')
        if 'features' not in declared and 'features' not in details:
            errors.append(f'details {split}: missing features')
    return checks


def check_trace(trace, dev, errors):
    result = {}
    for branch in ['open', 'direct']:
        records = trace.get(branch, [])
        if len(records) != 10:
            errors.append(f'trace {branch}: expected 10 rounds, got {len(records)}')
        verified = []
        root = f'root_{branch}'
        previous = dev['metrics'].get(root, {}).get('macro') if dev else None
        for i, record in enumerate(records):
            if not all(k in record for k in ['before', 'candidate', 'accepted']):
                errors.append(f'trace {branch} round {i+1}: missing fields')
                continue
            before, candidate = float(record['before']), float(record['candidate'])
            candidate_name = f'{branch}_r{i+1:02d}'
            if not dev or candidate_name not in dev['metrics']:
                errors.append(f'trace {branch} round {i+1}: missing dev candidate prediction {candidate_name}')
            elif not np.isclose(candidate, dev['metrics'][candidate_name]['macro'], rtol=1e-6, atol=1e-8):
                errors.append(f'trace {branch} round {i+1}: candidate does not match independently recomputed dev score')
            decision = candidate < before
            accepted = record['accepted']
            if not isinstance(accepted, bool):
                errors.append(f'trace {branch} round {i+1}: accepted must be boolean')
                continue
            if not np.isfinite([before, candidate]).all():
                errors.append(f'trace {branch} round {i+1}: nonfinite score')
            if accepted != decision:
                errors.append(f'trace {branch} round {i+1}: decision differs from strict dev improvement')
            if previous is not None and not np.isclose(before, previous, rtol=1e-6, atol=1e-8):
                errors.append(f'trace {branch} round {i+1}: before does not match previous retained score')
            previous = candidate if accepted else before
            verified.append({'round': i+1, 'recomputed_accept': decision, 'retained_score': previous})
        if dev and previous is not None and branch in dev['metrics']:
            if not np.isclose(previous, dev['metrics'][branch]['macro'], rtol=1e-6, atol=1e-8):
                errors.append(f'trace {branch}: final prediction score differs from retained dev score')
        result[branch] = verified
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    errors, warnings, splits = [], [], {}
    for name in ['dev', 'test']:
        split = load_split(args.run / f'{name}.npz', errors)
        if split:
            splits[name] = split
    if set(splits) == {'dev', 'test'}:
        overlap = set(splits['dev']['_groups']) & set(splits['test']['_groups'])
        if overlap:
            errors.append(f'dev/test share biological group IDs: {sorted(overlap)}')
    with (args.run / 'details.json').open(encoding='utf-8-sig') as handle:
        details = json.load(handle)
    with (args.run / 'trace.json').open(encoding='utf-8-sig') as handle:
        trace = json.load(handle)
    checks = check_details(details, splits, errors)
    trace_checks = check_trace(trace, splits.get('dev'), errors)
    for name, split in splits.items():
        if split['independent_group_count'] < 2:
            warnings.append(f'{name}: fewer than 2 independent groups; bootstrap uncertainty is not identifiable')
        del split['_groups'], split['_truth']
    warnings.append('Exported dev predictions verify decision arithmetic; absence of hidden test-driven model selection cannot be established from exports alone.')
    receipt = {'passed': not errors, 'errors': errors, 'warnings': warnings,
               'metric_definition': 'Per-query sqrt(mean squared error over features), then mean queries within each group, then equal-weight group mean.',
               'bootstrap': {'seed': SEED, 'draws': N_BOOT, 'unit': 'biological group', 'paired': True},
               'splits': splits, 'details_checks': checks, 'trace_checks': trace_checks,
               'stage_uncertainty': 'No causal attribution to intermediate stage is established by endpoint agreement; oracle/restart/sham contrasts must be inspected.',
               'scope': 'One study only; win rates pool groups within this study, never queries or bootstrap draws as independent experiments.'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(json.dumps({'passed': receipt['passed'], 'errors': errors, 'receipt': str(args.out)}, ensure_ascii=False))
    raise SystemExit(0 if receipt['passed'] else 1)


if __name__ == '__main__':
    main()
