"""Descriptive whole-culture permutation check for the prespecified direct FISH models."""

import argparse
import json
from pathlib import Path

import numpy as np

from fish_midpoint import TARGETS, crossfit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('forecasts', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = np.load(args.forecasts)
    x, y, orders = data['early'], data['future'], data['permutations']
    assert np.array_equal(orders[0], np.arange(len(y))) and len(orders) == 720
    open_mse = np.mean((data['open_mean'] - y) ** 2, axis=(0, 2))
    models = ('direct_signed', 'direct_ridge')
    gains = {m: [] for m in models}
    for i, order in enumerate(orders):
        pred, _ = crossfit(x[order], y, True)
        for m in models:
            if i == 0 and not np.allclose(pred[m], data[m], rtol=1e-12, atol=1e-15):
                raise ValueError(f'Failed to reproduce the frozen predictions for {m}')
            gains[m].append(open_mse - np.mean((pred[m] - y) ** 2, axis=(0, 2)))
    result = {'status': 'descriptive diagnostic added after the original readout', 'n_permutations': len(orders)}
    for m, values in gains.items():
        values = np.asarray(values)
        obs = values[0]
        as_favorable = (values > obs) | np.isclose(values, obs, rtol=1e-12, atol=1e-15)
        result[m] = {t: {'open_minus_direct_mse': float(obs[j]),
                         'n_at_least_as_favorable': int(as_favorable[:, j].sum()),
                         'upper_tail_fraction': float(as_favorable[:, j].mean())} for j, t in enumerate(TARGETS)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
