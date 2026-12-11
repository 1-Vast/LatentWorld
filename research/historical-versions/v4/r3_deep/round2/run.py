"""Fit a fixed spatial transition and reuse it on new labeled abstract graphs."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


SIZE = 8
NODES = SIZE * SIZE
SEEDS = (14, 28, 42, 56, 70, 84)
FAMILIES = ('axial', 'diagonal_rewired')
HORIZONS = (1, 2, 4, 8)
RULES = {'shared': .32, 'faster': .68, 'antidiffusive': -.12}
NOISE = .15


@dataclass
class Field:
    transition: np.ndarray
    shuffled: np.ndarray
    label: np.ndarray
    source: np.ndarray
    noise: np.ndarray


def rewire(edges, labels, rng):
    """Swap two edges while preserving per-node counts within each label."""
    for _ in range(60):
        positions = rng.choice(len(edges), size=2, replace=False)
        a, b = edges[positions[0]]
        c, d = edges[positions[1]]
        if rng.integers(2):
            c, d = d, c
        if len({a, b, c, d}) < 4 or labels[a] != labels[c] or labels[b] != labels[d]:
            continue
        first, second = tuple(sorted((a, d))), tuple(sorted((c, b)))
        if first not in edges and second not in edges:
            edges[positions[0]], edges[positions[1]] = first, second
            return


def make_field(rng, family, heldout):
    grid = np.arange(NODES).reshape(SIZE, SIZE)
    x, y = np.indices(grid.shape)
    labels = (x.ravel() % 2).astype(int)
    offsets = ((1, 0), (0, 1)) if family == 'axial' else ((1, 1), (0, 1))
    edges = sorted({tuple(sorted((i, j))) for offset in offsets for i, j in
                    zip(grid.ravel(), np.roll(grid, offset, axis=(0, 1)).ravel())})
    for _ in range(5 if family == 'axial' else 32):
        rewire(edges, labels, rng)
    adjacency = np.zeros((NODES, NODES))
    first, second = np.asarray(edges).T
    adjacency[first, second] = adjacency[second, first] = .25

    frequency = 2 if heldout else 1
    texture = np.cos(2 * np.pi * frequency * x.ravel() / SIZE + rng.uniform(0, 2 * np.pi))
    texture += np.sin(2 * np.pi * (frequency + 1) * y.ravel() / SIZE + rng.uniform(0, 2 * np.pi))
    label_mean = rng.normal(size=2)
    scale = 1.5 if heldout else .7
    source = label_mean[labels] + scale * texture + .35 * rng.standard_normal(NODES)

    relabel = rng.permutation(NODES)
    labels, source = labels[relabel], source[relabel]
    adjacency = adjacency[np.ix_(relabel, relabel)]
    shuffle = np.arange(NODES)
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        shuffle[indices] = rng.permutation(indices)
    shuffled = adjacency[np.ix_(shuffle, shuffle)]
    for matrix in (adjacency, shuffled):
        np.testing.assert_array_equal(matrix, matrix.T)
        np.testing.assert_array_equal(matrix.sum(1), np.ones(NODES))
        np.testing.assert_array_equal(matrix.diagonal(), np.zeros(NODES))
        np.testing.assert_array_equal(matrix @ (labels == 1), np.full(NODES, .5))
    assert not np.array_equal(adjacency, shuffled)
    return Field(adjacency, shuffled, labels, source, NOISE * rng.standard_normal((len(HORIZONS), NODES)))


def update(field, state, kappa):
    return state + kappa * (field.transition @ state - state)


def fit(fields):
    summary = {'true': [], 'shuffled': [], 'free': [], 'composition': []}
    targets = []
    for field in fields:
        source = field.source
        true_neighbor = field.transition @ source
        summary['true'].append((true_neighbor - source)[:, None])
        summary['shuffled'].append((field.shuffled @ source - source)[:, None])
        summary['free'].append(np.column_stack((np.ones(NODES), source, true_neighbor,
                                                field.transition @ true_neighbor)))
        summary['composition'].append((composition(field, source) - source)[:, None])
        targets.append(update(field, source, RULES['shared']) + field.noise[0] - source)
    target = np.concatenate(targets)
    result = {}
    design_info = {}
    for name, blocks in summary.items():
        design = np.concatenate(blocks)
        coefficients, _, rank, spectrum = np.linalg.lstsq(design, target, rcond=None)
        result[name] = coefficients if name == 'free' else float(np.clip(coefficients[0], 0, 1))
        design_info[name] = {'rank': int(rank), 'singular_min': float(spectrum[-1])}
    return result, design_info


def composition(field, state):
    means = np.array([state[field.label == c].mean() for c in (0, 1)])
    # Each node has the same split between its two neighbor labels.
    return np.full_like(state, means.mean())


def scores(field, forecast, truth, noise):
    observed = truth + noise
    wasserstein = np.mean([
        np.mean((np.sort(forecast[field.label == c]) - np.sort(observed[field.label == c])) ** 2)
        for c in (0, 1)
    ]) ** .5
    row, col = np.nonzero(np.triu(field.transition))
    edge_difference = np.mean((forecast[row] - forecast[col]) ** 2)
    true_difference = np.mean((observed[row] - observed[col]) ** 2)
    return dict(rmse=float(np.sqrt(np.mean((forecast - observed) ** 2))),
                clean_rmse=float(np.sqrt(np.mean((forecast - truth) ** 2))),
                stratified_w2=float(wasserstein),
                edge_variation_error=float(abs(edge_difference - true_difference)),
                mean_drift=float(abs(forecast.mean() - field.source.mean())))


def test_field(field, fitted, transferred, seed, family, section):
    forecasts = {arm: field.source.copy() for arm in (
        'persistence', 'composition', 'free_polynomial', 'local_diffusion',
        'transferred_diffusion', 'shuffled_refit', 'shuffled_at_test',
    )}
    truths = {name: field.source.copy() for name in RULES}
    polynomial = fitted['free']
    rows = []
    for h in range(1, max(HORIZONS) + 1):
        state = forecasts['composition']
        forecasts['composition'] = state + fitted['composition'] * (composition(field, state) - state)
        state = forecasts['free_polynomial']
        neighbor = field.transition @ state
        forecasts['free_polynomial'] = (polynomial[0] + (1 + polynomial[1]) * state +
                                        polynomial[2] * neighbor + polynomial[3] * (field.transition @ neighbor))
        for arm, operator, kappa in (
            ('local_diffusion', field.transition, fitted['true']),
            ('transferred_diffusion', field.transition, transferred['true']),
            ('shuffled_refit', field.shuffled, fitted['shuffled']),
            ('shuffled_at_test', field.shuffled, fitted['true']),
        ):
            state = forecasts[arm]
            forecasts[arm] = state + kappa * (operator @ state - state)
        for rule, kappa in RULES.items():
            truths[rule] = update(field, truths[rule], kappa)
        if h in HORIZONS:
            for rule, truth in truths.items():
                for arm, forecast in forecasts.items():
                    rows.append(dict(seed=seed, family=family, section=section, horizon=h,
                                     scenario=rule, arm=arm,
                                     **scores(field, forecast, truth, field.noise[HORIZONS.index(h)])))
        for arm in ('local_diffusion', 'transferred_diffusion', 'shuffled_refit', 'shuffled_at_test'):
            state = forecasts[arm]
            assert abs(state.mean() - field.source.mean()) < 1e-12
            assert np.linalg.norm(state - state.mean()) <= np.linalg.norm(field.source - state.mean()) + 1e-12
    return rows


def main(out):
    rows, fit_records = [], []
    for seed in SEEDS:
        training_seed, testing_seed = np.random.SeedSequence(seed).spawn(2)
        train_rng = np.random.default_rng(training_seed)
        test_rng = np.random.default_rng(testing_seed)
        fits = {}
        for family in FAMILIES:
            fitted, info = fit([make_field(train_rng, family, False) for _ in range(8)])
            fits[family] = fitted
            fit_records.append(dict(seed=seed, family=family, diffusion=fitted['true'],
                                    shuffled=fitted['shuffled'], composition=fitted['composition'],
                                    free_polynomial=fitted['free'].tolist(), design=info))
        for family, other in zip(FAMILIES, reversed(FAMILIES)):
            for section in range(12):
                field = make_field(test_rng, family, True)
                rows.extend(test_field(field, fits[family], fits[other], seed, family, section))

    grouped = defaultdict(list)
    metrics = ('rmse', 'clean_rmse', 'stratified_w2', 'edge_variation_error', 'mean_drift')
    for row in rows:
        grouped[(row['scenario'], row['horizon'], row['arm'])].append(row)
    summary = []
    for (scenario, horizon, arm), units in sorted(grouped.items()):
        assert len(units) == len(SEEDS) * len(FAMILIES) * 12
        summary.append(dict(scenario=scenario, horizon=horizon, arm=arm,
                            **{m: float(np.mean([u[m] for u in units])) for m in metrics}))
    out.mkdir(parents=True, exist_ok=False)
    path = out / 'unit_scores.csv'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(numpy=np.__version__, seeds=SEEDS, test_graphs=len(SEEDS) * len(FAMILIES) * 12,
                  rows=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  fit_records=fit_records, summary=summary)
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
