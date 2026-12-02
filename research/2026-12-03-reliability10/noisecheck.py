"""Independent replicate-noise calibration audit; never fits a prediction model.

python noisecheck.py --run ROOT --input-root DATA --out JSON
ROOT contains <dataset>/<fold>/freeze.json; DATA contains <dataset>.npz.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def rank(a):
    a = np.asarray(a)
    order = np.argsort(a, kind='stable')
    values = a[order]
    start = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    end = np.r_[start[1:], len(a)]
    result = np.empty(len(a), float)
    for lo, hi in zip(start, end):
        result[order[lo:hi]] = (lo + hi - 1) / 2
    return result


def corr(a, b, nuisance=None):
    mask = np.isfinite(a) & np.isfinite(b)
    if nuisance is not None:
        mask &= np.isfinite(nuisance)
    if mask.sum() < 4:
        return None
    ra, rb = rank(np.asarray(a)[mask]), rank(np.asarray(b)[mask])
    if nuisance is not None:
        design = np.column_stack([np.ones(mask.sum()), rank(np.asarray(nuisance)[mask])])
        ra -= design @ np.linalg.lstsq(design, ra, rcond=None)[0]
        rb -= design @ np.linalg.lstsq(design, rb, rcond=None)[0]
    if np.std(ra) < 1e-12 or np.std(rb) < 1e-12:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def average(a, axis=0):
    n = np.isfinite(a).sum(axis=axis)
    result = np.full(np.shape(np.sum(a, axis=axis)), np.nan, float)
    np.divide(np.nansum(a, axis=axis), n, out=result, where=n > 0)
    return result


def replicate_variance(rep):
    # rep [rows,k,genes]. Missing/single-replicate genes remain NaN, never zero.
    count = np.isfinite(rep).sum(axis=1)
    center = average(rep, axis=1)
    result = np.full(center.shape, np.nan)
    np.divide(np.nansum((rep - center[:, None]) ** 2, axis=1), count - 1,
              out=result, where=count >= 2)
    return result, count


def cross_energy(rep):
    # Each state's ordered cross-replicate product estimates squared true state.
    # Cross-state product uses all combinations; k does NOT imply temporal pairing.
    valid = np.isfinite(rep)
    n = valid.sum(axis=1)
    total = np.nansum(rep, axis=1)
    result = np.full(total.shape, np.nan)
    np.divide(total ** 2 - np.nansum(rep ** 2, axis=1), n * (n - 1),
              out=result, where=n >= 2)
    return result


def value_stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return {'n': int(len(values)), 'mean': float(values.mean()) if len(values) else None,
            'median': float(np.median(values)) if len(values) else None}


def audit(freeze_path, data_path, middle_index=1):
    lock = json.loads(freeze_path.read_text(encoding='utf-8'))
    data = np.load(data_path, allow_pickle=False)
    ids = data['ids'].astype(str)
    if len(set(ids)) != len(ids):
        raise ValueError('Input ids are not unique')
    lookup = {v: i for i, v in enumerate(ids)}
    roles = {role: [lookup[str(x)] for x in lock['roles'][role]] for role in ['train', 'dev', 'test']}
    sets = [set(v) for v in roles.values()]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError('Frozen role ids overlap')
    independence = {}
    for key in ['groups', 'donor_ids', 'culture_ids']:
        if key in data:
            vals = data[key].astype(str)
            overlap = {}
            for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]:
                overlap[a + '/' + b] = sorted(set(vals[roles[a]]) & set(vals[roles[b]]))
            independence[key] = overlap
    # Cuomo groups can be a conservative full-experiment transitive graph, including
    # unused bridge experiments. Audit actual selected cultures and donors instead.
    enforced = ['donor_ids', 'culture_ids'] if 'donor_ids' in data and 'culture_ids' in data else ['groups']
    if any(v for key in enforced for v in independence.get(key, {}).values()):
        raise ValueError('Nonindependent actual frozen roles: ' + json.dumps(independence))
    features = lock['features']
    genes = data['genes'].astype(str)
    if all(isinstance(v, int) for v in features):
        cols = np.asarray(features, dtype=int)
    else:
        gene_map = {v: i for i, v in enumerate(genes)}
        cols = np.array([gene_map[str(v)] for v in features])
    if len(cols) != 64 or len(set(cols)) != 64:
        raise ValueError('Expected exactly 64 unique frozen features')
    x = data['x'][..., cols].astype(float)
    rep = data['rep'][..., cols].astype(float)
    if x.ndim != 3 or rep.ndim != 4 or rep.shape[:2] != x.shape[:2]:
        raise ValueError('Expected x[n,t,g], rep[n,t,k,g]')
    available = np.isfinite(x).all(axis=-1)
    if np.any(np.isfinite(x).any(axis=-1) != available):
        raise ValueError('Partially missing genes within a time sample; no imputation permitted')
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, ddof=0, keepdims=True)
    if np.any(sd[available] <= 0):
        raise ValueError('Zero within-time sample standard deviation')
    x = (x - mu) / sd
    rep = (rep - mu[:, :, None, :]) / sd[:, :, None, :]
    if not np.allclose(average(rep, axis=2), x, atol=2e-5, rtol=2e-5, equal_nan=True):
        raise ValueError('x is not the observed replicate mean under common scaling')
    times = data['times'].tolist()
    # Only actual complete local three-state windows support this window's audit.
    mid = middle_index
    if not 0 < mid < len(times) - 1:
        raise ValueError('Middle index must have an observed-clock neighbor on both sides')
    all_roles = roles
    window_ok = available[:, [mid - 1, mid, mid + 1]].all(axis=1)
    roles = {role: [i for i in rows if window_ok[i]] for role, rows in all_roles.items()}
    noise, counts = replicate_variance(rep[:, mid])
    train_noise = average(noise[roles['train']])
    train_support = np.isfinite(noise[roles['train']]).sum(axis=0)
    train_abundance = average(x[roles['train'], mid])
    valid = np.flatnonzero(np.isfinite(train_noise))
    if len(valid) < 4:
        raise ValueError('Insufficient train replicate support to calibrate noise')
    order = valid[np.argsort(train_noise[valid], kind='stable')]
    q = max(1, len(order) // 4)
    low, high = order[:q], order[-q:]
    # Fixed gene sets and train noise estimates are reused verbatim on external roles.
    out = {'freeze': str(freeze_path), 'input': str(data_path),
           'freeze_sha256': hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
           'features': genes[cols].tolist(), 'times': times, 'middle_index': mid,
           'window_times': [times[mid-1], times[mid], times[mid+1]],
           'standardization': 'Each observed x[n,t,:]: mean and population std over its 64 genes; same time-specific affine map for every replicate at that time. Missing time samples remain absent.',
           'independence': independence, 'independence_keys_enforced': enforced,
           'train_noise': train_noise.tolist(),
           'train_support_per_gene': train_support.tolist(),
           'train_noise_vs_abundance_spearman': corr(train_noise, train_abundance),
           'low_noise_genes': genes[cols[low]].tolist(), 'high_noise_genes': genes[cols[high]].tolist(),
           'roles': {}}
    for role, rows in roles.items():
        observed = average(noise[rows])
        eligible = np.isfinite(noise[rows]).any(axis=1)
        lows = average(noise[rows][:, low], axis=1)
        highs = average(noise[rows][:, high], axis=1)
        lm, hm = value_stats(lows)['mean'], value_stats(highs)['mean']
        role_out = {
            'n_frozen_trajectories': len(all_roles[role]), 'n_trajectories': len(rows),
            'n_excluded_missing_window': len(all_roles[role]) - len(rows),
            'n_eligible_middle_trajectories': int(eligible.sum()),
            'available_samples_by_time': available[all_roles[role]].sum(axis=0).tolist(),
            'available_windows': [{'id': ids[i], 'observed_times': [times[t] for t in range(len(times)) if available[i, t]],
                                   'adjacent_observed_windows': [[times[t], times[t+1]] for t in range(len(times)-1) if available[i, t] and available[i, t+1]]}
                                  for i in all_roles[role]],
            'observed_noise_per_gene': observed.tolist(),
            'support_per_gene': np.isfinite(noise[rows]).sum(axis=0).tolist(),
            'middle_replicates_per_trajectory_gene_minmax': [[int(v.min()), int(v.max())] for v in counts[rows]],
            'train_noise_vs_observed_spearman': corr(train_noise, observed),
            'abundance_adjusted_rank_correlation': corr(train_noise, observed, train_abundance),
            'per_trajectory_correlations': [{'id': ids[i], 'rho': corr(train_noise, noise[i])} for i in rows],
            'low_noise_quartile_observed': value_stats(lows),
            'high_noise_quartile_observed': value_stats(highs),
            'high_over_low_mean_variance': hm / lm if lm is not None and lm > 0 and hm is not None else None,
            'interpretation': 'training fit/check only' if role == 'train' else 'external calibration of a frozen gene-noise ranking, not trajectory prediction accuracy',
        }
        joint = np.all(np.isfinite(rep[:, [mid - 1, mid]]).sum(axis=2) >= 2, axis=(1, 2))
        rrows = [i for i in rows if joint[i]]
        if rrows:
            start, middle = rep[rrows, mid - 1], rep[rrows, mid]
            product = cross_energy(start) + cross_energy(middle) - 2 * average(start, axis=1) * average(middle, axis=1)
            naive = (x[rrows, mid] - x[rrows, mid - 1]) ** 2
            role_out['independent_endpoint_crossproduct'] = {
                'n_eligible': len(rrows), 'ids': ids[rrows].tolist(),
                'mean_unbiased_change_energy': float(np.mean(product)),
                'mean_naive_change_energy': float(np.mean(naive)),
                'per_gene_unbiased_energy': average(product).tolist(),
                'n_negative_gene_estimates': int((average(product) < 0).sum()),
                'assumptions': 'Independent zero-mean errors across distinct replicates at both endpoints and no shared systematic bias. No temporal k matching. Negative estimates retained.',
            }
        else:
            role_out['independent_endpoint_crossproduct'] = {'n_eligible': 0, 'reason': 'No trajectory has at least two real replicates at both start and middle; single plates are not zero-error.'}
        out['roles'][role] = role_out
    return out


def clean(value):
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = []
    for freeze in sorted(args.run.rglob('freeze.json')):
        dataset = freeze.relative_to(args.run).parts[0]
        data = args.input_root / (dataset + '.npz')
        if not data.exists():
            results.append({'freeze': str(freeze), 'status': 'skipped', 'reason': 'Missing ' + str(data)})
            continue
        try:
            first = audit(freeze, data)
            additional = []
            for middle_index in range(2, len(first['times']) - 1):
                try:
                    additional.append({'status': 'ok', **audit(freeze, data, middle_index)})
                except (ValueError, KeyError, IndexError) as error:
                    additional.append({'status': 'invalid', 'middle_index': middle_index, 'reason': str(error)})
            results.append({'status': 'ok', **first, 'additional_windows': additional})
        except (ValueError, KeyError, IndexError) as error:
            results.append({'freeze': str(freeze), 'status': 'invalid', 'reason': str(error)})
    report = {'analysis': 'Frozen replicate-noise calibration audit', 'folds': results,
              'scope': 'Replicate variance estimates technical/plate plus sampling variation at the actual replicate level; not automatically independent-culture variability.',
              'common_baseline_warning': 'Two changes sharing one noisy baseline have positive error covariance. Do not call their correlation reproducible biological signal.',
              'results_are_predictions': False}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(clean(report), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'folds': len(results), 'ok': sum(r['status'] == 'ok' for r in results), 'out': str(args.out)}))


if __name__ == '__main__':
    main()
