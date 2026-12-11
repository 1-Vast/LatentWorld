"""Measure held-line transfer from an external 256→64→12 encoder."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run import cosine, ridge, rmse, sha256, split_cases, summarise


def encode(x, center, scale, parameters):
    w1, b1, w2, b2 = parameters
    return np.tanh(((x - center) / scale) @ w1 + b1) @ w2 + b2


def features(source, actions, train):
    source = (source - source[train].mean(0)) / source[train].std(0).clip(min=.05)
    source = source / np.sqrt(source.shape[1])
    return np.column_stack((np.ones(len(source)), source, actions,
                            (source[:, :, None] * actions[:, None, :]).reshape(len(source), -1)))


def compare(data, checkpoint, reconstruction, panel):
    rng = np.random.default_rng(2026)
    parameter_keys = ('w1', 'b1', 'w2', 'b2')
    weights = tuple(checkpoint[key] for key in parameter_keys)
    reconstruct_weights = tuple(reconstruction[key] for key in parameter_keys)
    random_weights = tuple(rng.permutation(w.ravel()).reshape(w.shape) for w in weights)
    center, scale = checkpoint['center'], checkpoint['scale']
    if not np.array_equal(data['genes'], np.asarray(panel)):
        raise ValueError('Feature panel or order differs between source and target')
    labels = data['well_labels']
    source = data['reference']
    y = data['observed'] - source
    actions = []
    for column in (4, 5):
        keys, ids = np.unique(labels[:, column], return_inverse=True)
        actions.append(np.eye(len(keys))[ids])
    actions = np.column_stack(actions)
    rows, choices = [], []
    for held, train, validation, test in split_cases(labels):
        controls = data['control_cell_groups']
        included = (controls[:, 0] != held) & (controls[:, 1] == 'rep1')
        pool = data['control_cells'][included]
        modes = {'source': (center, scale), 'target': (pool.mean(0), pool.std(0).clip(min=.05))}
        for scaling, (location, spread) in modes.items():
            for name, matrices in [('predictive', weights), ('reconstruction', reconstruct_weights),
                                   ('shuffled', random_weights)]:
                arm = f'{scaling}_{name}'
                x = features(encode(source, location, spread, matrices), actions, train)
                candidates = []
                for alpha in (.01, .1, 1., 10., 100.):
                    fit = ridge(x[train], y[train], alpha)
                    candidates.append((rmse(y[validation], x[validation] @ fit).mean(), alpha, fit))
                valid, alpha, fit = min(candidates, key=lambda candidate: candidate[0])
                prediction = x[test] @ fit
                errors, directions = rmse(y[test], prediction), cosine(y[test], prediction)
                choices.append(dict(arm=arm, held=held, alpha=alpha, validation_rmse=float(valid)))
                for index, error, direction in zip(test, errors, directions, strict=True):
                    line, replicate, plate, well = labels[index, :4]
                    rows.append(dict(line=line, replicate=replicate, plate=plate, well=well,
                                     arm=arm, seed=0, rmse=float(error), delta_cosine=float(direction)))
    return rows, choices


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('data', 'checkpoint', 'reconstruction', 'manifest', 'out'):
        parser.add_argument('--' + option, type=Path, required=True)
    args = parser.parse_args()
    panel = json.loads(args.manifest.read_text(encoding='utf-8-sig'))['expression_genes']
    with (np.load(args.data) as data, np.load(args.checkpoint) as checkpoint,
          np.load(args.reconstruction) as reconstruction):
        for key in ('center', 'scale'):
            np.testing.assert_array_equal(checkpoint[key], reconstruction[key])
        rows, tuning = compare(data, checkpoint, reconstruction, panel)
    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(checkpoint_sha256=sha256(args.checkpoint), reconstruction_sha256=sha256(args.reconstruction),
                  manifest_sha256=sha256(args.manifest), input_sha256=sha256(args.data),
                  script_sha256=sha256(Path(__file__)), tuning=tuning, **summarise(rows))
    (args.out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (args.out / 'unit_scores.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
