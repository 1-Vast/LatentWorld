"""Recompute each fold using a direct augmented least-squares system."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def main():
    with (HERE/'folds.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    aggregate = HERE/'aggregate.npz'
    with np.load(aggregate, allow_pickle=False) as source:
        history, x, y, drug, repeat, dose = (source[key] for key in ('cuomo', 'source', 'target', 'drug', 'repeat', 'dose'))
    steps, changes = history[:, :-1], np.diff(history, axis=1)
    spread = np.maximum(np.std(steps, axis=(0, 1)), .05)
    steps = ((steps-np.mean(steps, axis=0))/spread).reshape(-1, 16)
    changes = ((changes-np.mean(changes, axis=0))/spread).reshape(-1, 16)
    basis = np.sqrt(len(steps))*np.eye(16)
    zero = np.zeros_like(basis)
    prior = np.linalg.lstsq(np.vstack((steps, basis)), np.vstack((changes, zero)), rcond=None)[0]
    largest = 0.
    for row in rows:
        held, rep = int(row['held_drug_index']), int(row['target_repeat'])-1
        train, test = (drug != held) & (repeat != rep), (drug == held) & (repeat == rep)
        assert (train.sum(), test.sum()) == (120, 12)
        x_scale = np.maximum(np.std(x[train], axis=0), .05)
        normalized = (x-np.mean(x[train], axis=0))/x_scale
        log_dose = np.log(dose)
        design = np.column_stack((np.ones(len(x)), log_dose, normalized))
        shrinkage = np.column_stack((np.zeros((16, 2)), np.eye(16)))*np.sqrt(train.sum())
        labels = (y[train]-x[train])/x_scale
        effects = {'zero_effect': np.zeros_like(x[test])}
        simple = np.linalg.lstsq(design[train, :2], labels, rcond=None)[0]
        effects['dose_only'] = (design[test, :2]@simple)*x_scale
        for arm, anchor in [('reset', zero), ('inherited', prior)]:
            fitted = np.linalg.lstsq(np.vstack((design[train], shrinkage)),
                                     np.vstack((labels, anchor*np.sqrt(train.sum()))), rcond=None)[0]
            effects[arm] = (design[test]@fitted)*x_scale
        for arm, prediction in effects.items():
            error = np.sqrt(np.mean((y[test]-x[test]-prediction)**2, axis=1)).mean()
            largest = max(largest, abs(float(row[arm])-float(error)))
    assert largest < 1e-12
    receipt = {'independent_fold_count': len(rows), 'checked_fold_arm_scores': len(rows)*4,
               'maximum_absolute_difference': largest,
               'aggregate_sha256': hashlib.sha256(aggregate.read_bytes()).hexdigest()}
    (HERE/'verification.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
