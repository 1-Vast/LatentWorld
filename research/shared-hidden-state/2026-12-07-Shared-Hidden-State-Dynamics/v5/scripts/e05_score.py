"""Score frozen endpoint predictions without importing the training path."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


def diagonal(a, b):
    return np.einsum('ij,ij->i', a, b, dtype=np.float64)


def row_metrics(target, predicted, common, correction):
    count = target.shape[1]
    squared = diagonal(target - predicted, target - predicted) / count
    common_squared = diagonal(target - common, target - common) / count
    correction_squared = diagonal(correction, correction) / count
    inner = diagonal(target - common, correction) / count
    denom = np.sqrt(diagonal(target, target) * diagonal(predicted, predicted))
    cosine = np.divide(diagonal(target, predicted), denom, out=np.zeros_like(denom), where=denom > 0)
    return squared, common_squared, correction_squared, inner, cosine


def summary(m):
    e, b, d, a, c = m.mean(axis=-1)
    return {'rmse': float(np.sqrt(e)), 'mse': float(e),
            'r2_vs_common': float(1 - e / b) if b else None,
            'correction_rms': float(np.sqrt(d)), 'correction_alignment': float(a / np.sqrt(b * d)) if b and d else None,
            'mean_cosine': float(c)}


def scoped_metrics(endpoint, differential, groups):
    for name, index in groups.items():
        result = {'subset': name, 'treated_wells': len(index) // 2}
        for metric, block in [('endpoint', endpoint), ('difference', differential)]:
            result.update({f'{metric}_{k}': v for k, v in summary(block[:, index]).items()})
        yield result


def contrasts(labels, observed, predictions, common):
    # Average the two target-reference orientations over each physical treated well.
    arrays = [arr.reshape(-1, 2, arr.shape[-1]).mean(1) for arr in (observed, predictions, common)]
    pair_indices = []
    for _, group in labels.iloc[::2].reset_index(drop=True).groupby(['hours', 'perturbation', 'dose']):
        if group.line.nunique() > 1:
            pair_indices.extend(combinations(group.index, 2))
    if not pair_indices:
        return {'contrasts': 0, 'difference_of_differences_rmse': None, 'difference_of_differences_cos': None}
    rows = np.asarray(pair_indices)
    y, p, b = [arr[rows[:, 0]] - arr[rows[:, 1]] for arr in arrays]
    report = summary(np.stack(row_metrics(y, p, b, p - b)))
    return {'contrasts': len(rows), 'difference_of_differences_rmse': report['rmse'],
            'difference_of_differences_cos': report['mean_cosine'], 'difference_of_differences_r2_vs_common': report['r2_vs_common']}


def evaluate(run_dir, model_type, fold):
    with np.load(fold / 'targets.npz') as target:
        mask = target['observed']
        labels = pd.DataFrame({name: target[name] for name in ['line', 'hours', 'perturbation', 'dose', 'test_sid']})
        test_y, test_x, test_ref = [target[k] for k in ['test_y', 'test_x', 'test_ref']]
        assert np.array_equal(test_y[::2], test_y[1::2])
        assert np.array_equal(test_x[::2], test_ref[1::2]) and np.array_equal(test_x[1::2], test_ref[::2])
        assert np.all(test_x != test_ref)
        assert not set(np.r_[test_y, test_x, test_ref]) & set(np.r_[target['train_y'], target['train_x'], target['train_ref']])
        y, diff, b, db = [target[k][:, mask] for k in ['endpoint', 'differential', 'common_abs', 'common_delta']]
        ctrl = target['control_distance'][:, mask]
        control_rmse = float(np.sqrt(np.mean(ctrl.astype('f8') ** 2)))
    partitions = {'all': np.arange(len(labels))}
    for dimension in ['line', 'hours', 'test_sid']:
        partitions.update({f'{dimension}/{name}': rows for name, rows in labels.groupby(dimension).indices.items()})
    actions = {f'perturbation/{name}': ix for name, ix in labels.groupby('perturbation').indices.items()}
    for prediction in sorted(fold.glob('*.npz')):
        name = prediction.stem
        if name == 'targets' or (model_type == 'scratch' and not name.startswith('B2_true_response')):
            continue
        with np.load(prediction) as pred:
            end, response = pred['endpoint'][:, mask], pred['differential'][:, mask]
        assert end.shape == y.shape and response.shape == diff.shape
        assert np.isfinite(end).all() and np.isfinite(response).all()
        end_rows = np.stack(row_metrics(y, end, b, end - b))
        diff_rows = np.stack(row_metrics(diff, response, db, response - db))
        assert np.max(np.abs(end_rows[0] - (end_rows[1] + end_rows[2] - 2 * end_rows[3]))) < 1e-6
        contrast = contrasts(labels, diff, response, db) if fold.name.startswith('hold_rep') else {}
        info = {'run': model_type, 'fold': fold.name, 'model': name, 'control_to_control_rmse': control_rmse}
        for row in scoped_metrics(end_rows, diff_rows, partitions):
            yield 'report', info | row | (contrast if row['subset'] == 'all' else {})
        for row in scoped_metrics(end_rows, diff_rows, actions):
            yield 'action', info | row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runs', nargs='+', default=['warm', 'scratch'])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results, actions = [], []
    for label in args.runs:
        run = args.root / label
        if not (run / 'finished.json').exists():
            raise RuntimeError(f'Run has no completion marker: {run}')
        for fold in sorted(run.glob('hold_*')):
            for kind, row in evaluate(run, label, fold):
                (results if kind == 'report' else actions).append(row)
    pd.DataFrame(results).to_csv(args.out / 'by_fold_group.csv', index=False)
    pd.DataFrame(actions).to_csv(args.out / 'by_action.csv', index=False, quoting=csv.QUOTE_MINIMAL)
    overall = [row for row in results if row['subset'] == 'all']
    (args.out / 'overall.json').write_text(json.dumps(overall, indent=2) + '\n')
    print(json.dumps({'score_rows': len(results), 'action_rows': len(actions), 'overall_rows': len(overall)}))


if __name__ == '__main__':
    main()
