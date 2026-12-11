"""Predict the Figure 3b timed FISH contrasts in leave-one-culture-out folds."""

import argparse
import hashlib
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import nnls

from audit_fish import group_key, sheet_rows


EQUIVALENT = ((1, 5, 11), (2, 6, 12), (3, 7, 13), (4, 8, 14), (9, 15), (10, 16))
UNITS = tuple(e[-1] for e in EQUIVALENT)
GENES = ('FKBP5', 'LTBP1', 'TGM2')
CHANNELS = ('a594', 'cy3', 'cy5')
TARGETS = ('shared_tram_history_difference', 'dex_prefix_suffix_difference')
MODELS = ('open_mean', 'skip_identity', 'shared_gain', 'direct_signed', 'direct_ridge')


def verify_design(path, audit):
    if hashlib.sha256(path.read_bytes()).hexdigest() != audit['workbook_sha256']:
        raise ValueError('The culture identity audit belongs to a different workbook')
    expected = {((a, i), (b, i)) for labels in EQUIVALENT for a, b in combinations(labels, 2) for i in range(1, 7)}
    for field in ['duplicate_observations', 'duplicate_geometry']:
        pairs = set()
        for p in audit[field]:
            if list(p['rows']) != [p['shared']] * 2:
                raise ValueError(f'Partial cell overlap requires review: {p}')
            pairs.add(tuple(tuple(v) for v in p['groups']))
        if pairs != expected:
            raise ValueError(f'Unexpected culture equivalences for {field}')
    counts = [sum(r['rows'] for r in audit['groups'] if r['dataset'] in UNITS and r['sample'] == i) for i in range(1, 7)]
    if min(counts) != 602 or max(counts) != 806:
        raise ValueError(f'Condition totals inconsistent with the Figure 3b caption: {counts}')
    return counts


def workbook_means(path):
    wb = load_workbook(path, read_only=True, data_only=True)
    keys = {'dataset_identifier', 'sample_identifier'}
    sums = np.zeros((len(UNITS), 6, 3))
    n = np.zeros(sums.shape, dtype=int)
    names, _, rows = sheet_rows(wb['Figure 3b'], keys)
    indices = [names.index(f'{ch}_areanorm_RNApermicron2') for ch in CHANNELS]
    for row in rows:
        key = group_key(dict(zip(names, row)))
        if key is None or key[0] not in UNITS:
            continue
        i, j = UNITS.index(key[0]), key[1] - 1
        for k, col in enumerate(indices):
            value = row[col]
            if isinstance(value, (int, float)) and np.isfinite(value):
                sums[i, j, k] += value
                n[i, j, k] += 1
    if np.any(n == 0):
        raise ValueError(f'Missing finite cell measurements in {np.argwhere(n == 0).tolist()}')
    summary = np.full(sums.shape, np.nan)
    names, _, rows = sheet_rows(wb['Figure 3b summary'], keys)
    for row in rows:
        data = dict(zip(names, row))
        key = group_key(data)
        if key is None or key[0] not in UNITS:
            continue
        i, j = UNITS.index(key[0]), key[1] - 1
        if np.isfinite(summary[i, j]).any():
            raise ValueError(f'Duplicate published summary cell {key}')
        summary[i, j] = [data[f'{ch}_mean'] for ch in CHANNELS]
    wb.close()
    original = sums / n
    if not np.allclose(original, summary, rtol=1e-5, atol=1e-7):
        raise ValueError(f'Raw and published group means differ: {np.nanmax(abs(original - summary))}')
    return original, n, float(np.max(abs(original - summary)))


def contrasts(means):
    vehicle, dex, dex_off, vehicle_tram, dex_tram = means[:, :5].transpose(1, 0, 2)
    return np.stack((dex - vehicle, dex), axis=1), np.stack((dex_tram - vehicle_tram, dex_tram - dex_off), axis=1)


def gains(xc, yc):
    xx = np.sum(xc * xc, axis=(0, 2))
    xy = np.sum(xc * yc, axis=(0, 2))
    if np.any(xx <= 0):
        raise ValueError('Early matched contrasts have zero between-culture variance in this fold')
    signed = xy / xx
    # The two faces of the feasible set are H=0 with B<=0, and H=B>=0.
    h, b = signed
    diagonal = max(0.0, xy.sum() / xx.sum())
    candidates = [[0.0, min(0.0, b)], [diagonal, diagonal]]
    if h >= 0 and b <= h:
        candidates.append(signed)
    feasible = min(candidates, key=lambda s: np.sum(xx * np.square(s - signed)))
    return np.asarray(feasible), signed


def ridge_prediction(xc, yc, delta):
    design = xc.reshape(len(xc), -1)
    outputs = yc.reshape(len(yc), -1)
    u, s, vt = np.linalg.svd(design, full_matrices=False)
    eig = (s / s[0]) ** 2
    target_df = 2 / outputs.shape[1]
    low, high = 0.0, eig.sum() / target_df
    for _ in range(55):
        lam = (low + high) * 0.5
        if np.sum(eig / (eig + lam)) > target_df:
            low = lam
        else:
            high = lam
    shrink = s / (s * s + high * s[0] ** 2)
    weights = (vt.T * shrink) @ (u.T @ outputs)
    prediction = (delta.ravel() @ weights).reshape(yc.shape[1:])
    edf = outputs.shape[1] * np.sum(eig / (eig + high))
    return prediction, float(edf)


def crossfit(x, y, all_models):
    pred = {m: np.zeros_like(y) for m in (MODELS if all_models else ['shared_gain'])}
    params = []
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        xmean, ymean = x[train].mean(0), y[train].mean(0)
        xc, yc, delta = x[train] - xmean, y[train] - ymean, x[i] - xmean
        feasible, signed = gains(xc, yc)
        pred['shared_gain'][i] = ymean + feasible[:, None] * delta
        if all_models:
            pred['open_mean'][i] = ymean
            pred['skip_identity'][i] = ymean + np.array([[1], [0]]) * delta
            pred['direct_signed'][i] = ymean + signed[:, None] * delta
            ridge, edf = ridge_prediction(xc, yc, delta)
            pred['direct_ridge'][i] = ymean + ridge
            params.append({'a_tram': float(feasible[0]), 'a_vehicle': float(feasible[0] - feasible[1]),
                           'signed': signed.tolist(), 'ridge_slope_edf': edf})
    return pred, params


def stats(errors):
    squared = errors ** 2
    mse = np.mean(squared, axis=(0, 2))
    return {t: {'mse': float(mse[j]), 'rmse': float(np.sqrt(mse[j])),
                'mae': float(np.mean(abs(errors[:, j]))),
                'culture_mse': squared[:, j].mean(1).tolist(), 'gene_mse': squared[:, j].mean(0).tolist()}
            for j, t in enumerate(TARGETS)}


def independent_replay(x, y, pred):
    replay = []
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        mx, my = x[train].mean(0), y[train].mean(0)
        dx, dy = x[train] - mx, y[train] - my
        h, d = dx[:, 0].ravel(), dx[:, 1].ravel()
        # Fit aT and aV in their original parametrization, independently of the projection above.
        design = np.column_stack((np.r_[h, d], np.r_[np.zeros_like(h), -d]))
        at, av = nnls(design, np.r_[dy[:, 0].ravel(), dy[:, 1].ravel()])[0]
        replay.append(my + np.array([[at], [at - av]]) * (x[i] - mx))
    diff = float(np.max(abs(np.asarray(replay) - pred['shared_gain'])))
    if diff > 1e-10:
        raise AssertionError(f'Independent physical-gain replay differs by {diff}')
    return diff


def analyze(means, out):
    x, y = contrasts(means)
    pred, params = crossfit(x, y, True)
    replay_error = independent_replay(x, y, pred)
    metrics = {m: stats(array - y) for m, array in pred.items()}
    open_mse = np.mean((pred['open_mean'] - y) ** 2, axis=(0, 2))
    all_orders, null = [], []
    for order in permutations(range(len(x))):
        rearranged, _ = crossfit(x[list(order)], y, False)
        mse = np.mean((rearranged['shared_gain'] - y) ** 2, axis=(0, 2))
        all_orders.append(order)
        null.append(open_mse - mse)
    null = np.asarray(null)
    observed = open_mse - np.mean((pred['shared_gain'] - y) ** 2, axis=(0, 2))
    if not np.allclose(null[0], observed, rtol=1e-12, atol=1e-15):
        raise AssertionError('Identity permutation must reproduce original score')
    ties = np.isclose(null, observed, rtol=1e-12, atol=1e-15)
    pvals = np.mean((null > observed) | ties, axis=0)
    np.savez_compressed(out / 'fish_forecasts.npz', units=UNITS, means=means, early=x, future=y,
                        permutations=np.asarray(all_orders), shuffled_gain=null, **pred)
    result = {'cultures': UNITS, 'genes': GENES, 'targets': TARGETS, 'metrics': metrics,
              'open_minus_shared_mse': dict(zip(TARGETS, observed.tolist())),
              'exact_upper_tail_p': dict(zip(TARGETS, pvals.tolist())), 'n_permutations': len(null),
              'fold_tram_vehicle_gains_and_direct_controls': params}
    verify = {'n_cultures': len(UNITS), 'train_per_fold': len(UNITS) - 1,
              'independent_nnls_prediction_max_abs_difference': replay_error,
              'identity_permutation_max_abs_gain_difference': float(np.max(abs(null[0] - observed))),
              'max_abs_ridge_slope_edf_difference_from_two': max(abs(p['ridge_slope_edf'] - 2) for p in params)}
    return result, verify


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook', type=Path)
    parser.add_argument('audit', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding='utf-8'))
    condition_counts = verify_design(args.workbook, audit)
    args.out.mkdir(exist_ok=True, parents=True)
    means, counts, mean_error = workbook_means(args.workbook)
    result, verify = analyze(means, args.out)
    verify.update({'equivalent_dataset_labels': EQUIVALENT, 'unique_cells_per_condition': condition_counts,
                   'raw_finite_counts_per_culture_sample_gene': counts.tolist(),
                   'workbook_sha256': audit['workbook_sha256'], 'workbook_raw_vs_summary_max_abs_difference': mean_error})
    for name, doc in [('fish_scores.json', result), ('fish_verification.json', verify)]:
        (args.out / name).write_text(json.dumps(doc, indent=2, allow_nan=False) + '\n', encoding='utf-8')
