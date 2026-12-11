"""Leave one patient out on published NeoLetExe composition and pathology."""
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import openpyxl


def ridge(x, y, query):
    center = x.mean(0)
    scale = x.std(0).clip(min=0.02)
    train = (x - center) / scale
    offset = y.mean(0)
    weights = np.linalg.solve(train.T @ train + 10 * np.eye(x.shape[1]), train.T @ (y - offset))
    return offset + ((query - center) / scale) @ weights


def run(archive):
    with zipfile.ZipFile(archive) as source:
        contents = source.read('41588_2026_2811_MOESM4_ESM.xlsx')
    book = openpyxl.load_workbook(io.BytesIO(contents), read_only=True, data_only=True)
    clinical = {r[0]: (r[10], r[17]) for r in book['Supplementary Table 1'].values if isinstance(r[0], int)}
    assert all(order in {'LET-EXE', 'EXE-LET'} for order, _ in clinical.values())
    visits, batches = {}, {}
    for sample, patient, visit, batch, *_ in book['Supplementary Table 2'].values:
        if isinstance(patient, int):
            assert (patient, visit) not in visits
            visits[patient, visit] = sample
            batches[patient, visit] = batch
    compositions = {}
    for row in list(book['Supplementary Table 10'].values)[5:78]:
        assert row[0] == row[20] and row[0] not in compositions
        compositions[row[0]] = np.array(row[1:20], dtype=float) / 100
    assert set(compositions) == set(visits.values())
    np.testing.assert_allclose(np.stack(list(compositions.values())).sum(1), 1, atol=1e-8)
    endpoints = {'< 50%': 0., '> 50%': 1.}
    times = ('Baseline', 'CO', 'EOT')
    patients = sorted(p for p, (_, label) in clinical.items()
                      if label in endpoints and all((p, visit) in visits for visit in times))
    start, mid, end = [np.stack([compositions[visits[p, visit]] for p in patients]) for visit in times]
    orders = np.array([clinical[p][0] == 'LET-EXE' for p in patients])
    labels = np.array([endpoints[clinical[p][1]] for p in patients])
    base, observed = np.c_[orders, start], np.c_[orders, mid]
    combined = np.c_[base, mid]
    visit_batches = np.array([[batches[p, visit] for visit in times] for p in patients])
    support = np.zeros(len(times), dtype=int)
    losses = {'composition_mse': [], 'residual_tumor_brier': []}
    for index in range(len(patients)):
        fit = np.arange(len(patients)) != index
        same_order = fit & (orders == orders[index])
        predicted = np.r_[orders[index], ridge(base[fit], mid[fit], base[index])]
        support += (visit_batches[fit] == visit_batches[index]).any(0)
        # Encode only the batch known when each input is observed.
        start_batch, mid_batch = (
            visit_batches[:, i, None] == np.unique(visit_batches[fit, i])
            for i in (0, 1)
        )
        batch_base = np.c_[base, start_batch]
        batch_observed = np.c_[observed, mid_batch]
        batch_combined = np.c_[combined, start_batch, mid_batch]
        for task, target, context in (
            ('composition_mse', end, end[same_order].mean(0)),
            ('residual_tumor_brier', labels, labels[same_order].mean()),
        ):
            estimates = dict(order_mean=context, baseline=ridge(base[fit], target[fit], base[index]),
                             observed=ridge(observed[fit], target[fit], observed[index]),
                             baseline_and_observed=ridge(combined[fit], target[fit], combined[index]),
                             batch_baseline=ridge(batch_base[fit], target[fit], batch_base[index]),
                             batch_observed=ridge(batch_observed[fit], target[fit], batch_observed[index]),
                             batch_combined=ridge(batch_combined[fit], target[fit], batch_combined[index]),
                             predicted=ridge(observed[fit], target[fit], predicted))
            losses[task].append({arm: float(np.square((np.clip(value, 0, 1) if target.ndim == 1 else value)
                                                       - target[index]).mean())
                                 for arm, value in estimates.items()})
    comparisons = {'composition_mse': 'baseline', 'residual_tumor_brier': 'order_mean'}
    sensitivity = {}
    for task, comparator in comparisons.items():
        delta = np.array([row['predicted'] - row[comparator] for row in losses[task]])
        # Drop one held-out loss from the aggregation, retaining the original fitted folds.
        omit_one = (delta.sum() - delta) / (len(delta) - 1)
        sensitivity[task] = dict(comparator=comparator, mean_delta=float(delta.mean()),
                                 lower_loss_patients=int((delta < 0).sum()),
                                 omit_one_score_range=[float(omit_one.min()), float(omit_one.max())],
                                 mean_delta_by_order={'LET-EXE': float(delta[orders].mean()),
                                                      'EXE-LET': float(delta[~orders].mean())})
    return dict(workbook_sha256=hashlib.sha256(contents).hexdigest(), patients=len(patients),
                feature_count=start.shape[1], order_counts={'LET-EXE': int(orders.sum()),
                                                           'EXE-LET': int((~orders).sum())},
                high_residual_tumor=int(labels.sum()), ridge_alpha=10,
                same_visit_batch_supported_folds=dict(zip(times, map(int, support))),
                scores={task: {arm: float(np.mean([row[arm] for row in rows])) for arm in rows[0]}
                        for task, rows in losses.items()}, sensitivity=sensitivity)


if __name__ == '__main__':
    archive, output = map(Path, sys.argv[1:])
    output.write_bytes((json.dumps(run(archive), indent=2) + '\n').encode())
