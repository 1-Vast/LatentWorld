"""Post-exposure P1 and P2 diagnostics, separated from the pre-treatment benchmark."""
import itertools
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


def log_diversity(sheet):
    rows = iter(sheet.values)
    header = next(rows)[1:]
    total = np.zeros(len(header))
    sum_xlogx = np.zeros(len(header))
    for block in iter(lambda: list(itertools.islice(rows, 4096)), []):
        counts = np.asarray([row[1:] for row in block], dtype=float)
        counts = np.nan_to_num(counts)
        assert np.all(counts >= 0)
        total += counts.sum(0)
        sum_xlogx += (counts * np.log(np.maximum(counts, 1))).sum(0)
    entropy = np.log(np.maximum(total, 1)) - sum_xlogx / np.maximum(total, 1)
    return {key: float(h) if n else None for key, h, n in zip(header, entropy, total)}


def forecast(train_x, train_y, x):
    mean = train_x.mean()
    scale = train_x.std()
    if scale < 1e-12:
        return train_y.mean(0)
    standard = (train_x - mean) / scale
    coef = standard @ (train_y - train_y.mean(0)) / (standard @ standard + 4)
    return train_y.mean(0) + (x - mean) / scale * coef


data = np.load('curves_and_predictions.npz')
output = {}
audit = {}
saved = {}
book = load_workbook('Supp_Data_2.xlsx', read_only=True, data_only=True)
for line in ['HCTbc', 'SW6bc']:
    div = log_diversity(book[line + '_Barcode_Data'])
    audit[line] = div
    numbers = [k for k in range(1, 5) if all(div[f'DT{k}_P{i}'] is not None for i in (1, 2))]
    ix = [data['sources'].tolist().index(f'{line}_DT_{k}') for k in numbers]
    curves = data['observed'][ix]
    p1 = np.asarray([div[f'DT{k}_P1'] for k in numbers])
    p2 = np.asarray([div[f'DT{k}_P2'] for k in numbers])
    methods = {}
    for i in range(len(numbers)):
        train = np.arange(len(numbers)) != i
        def eval_curve(name, estimates):
            values = methods.setdefault(name, [])
            a, b = np.triu_indices(curves.shape[1], 1)
            fold = []
            for pred in estimates:
                d = (curves[i] - pred)[a] - (curves[i] - pred)[b]
                fold.append([np.mean(d ** 2), curves[i, np.argmin(pred)] - curves[i].min()])
            values.append(np.mean(fold, axis=0))
            saved[f'{line}_{numbers[i]}_{name}'] = np.asarray(estimates)
        def readout(current, z):
            return forecast(current[train], curves[train], z)
        def step(z):
            return forecast(p1[train], p2[train], z)
        eval_curve('skip', [curves[train].mean(0)])
        eval_curve('measured_P1_direct', [readout(p1, p1[i])])
        eval_curve('wrong_P1_direct', [readout(p1, z) for z in p1[train]])
        eval_curve('predicted_P2', [readout(p2, step(p1[i]))])
        eval_curve('wrong_predicted_P2', [readout(p2, step(z)) for z in p1[train]])
        eval_curve('measured_P2_restart', [readout(p2, p2[i])])
        eval_curve('wrong_measured_P2', [readout(p2, z) for z in p2[train]])
    output[line] = {key: {'diff_rmse': float(np.sqrt(np.mean(np.asarray(vals)[:, 0]))),
                          'best_dose_regret': float(np.mean(np.asarray(vals)[:, 1]))}
                    for key, vals in methods.items()}

np.savez('update-predictions.npz', **saved)
Path('updates.json').write_text(json.dumps({'scores': output, 'measured_entropy': audit}, indent=2))
print(json.dumps(output), flush=True)
