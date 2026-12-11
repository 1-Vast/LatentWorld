"""Evaluate task-specific source state, strict time extrapolation and causal queries."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ALPHAS = (0.1, 1., 10.)
RANKS = (2, 8, 24)


def paired_error(prediction, target, units):
    errors = np.sqrt(np.mean(np.square(prediction - target), axis=1))
    scores = {unit: float(np.mean(errors[units == unit])) for unit in np.unique(units)}
    return {'macro': float(np.mean(list(scores.values()))), 'components': scores}


def fit(train_x, train_y, alpha, rank=None):
    center = train_x.mean(0)
    scale = np.maximum(train_x.std(0), 0.05) * np.sqrt(train_x.shape[1])
    x = (train_x - center) / scale
    y_center = train_y.mean(0)
    u, s, v = np.linalg.svd(x, full_matrices=False)
    if rank is None:
        weight = (u.T @ (train_y - y_center)) * (s / (s*s + alpha))[:, None]
        return lambda query: ((query-center)/scale) @ v.T @ weight + y_center
    penalty = np.sqrt(s*s + alpha)
    whitened = (u.T @ (train_y - y_center)) * (s/penalty)[:, None]
    directions, _, readout = np.linalg.svd(whitened, full_matrices=False)
    dimensions = min(rank, len(s))
    projection = (v.T / penalty) @ directions[:, :dimensions]
    loading = directions[:, :dimensions].T @ whitened
    return lambda query: ((query-center)/scale) @ projection @ loading + y_center


def known_endpoint(mean, split, unit, experiment):
    x, y = mean[:, 2], mean[:, 3]
    train, val, test = (split == label for label in ('train', 'validation', 'test'))
    center = y[train].mean(0)
    models = {'no_source': lambda query: np.broadcast_to(center, query.shape),
              'persistence': lambda query: query,
              'average_change': lambda query: query + (y[train]-x[train]).mean(0)}
    selected = {}
    for name, rank_grid in [('ridge', (None,)), ('reduced_rank_ridge', RANKS)]:
        candidates = [(alpha, rank, fit(x[train], y[train], alpha, rank))
                      for alpha in ALPHAS for rank in rank_grid]
        alpha, rank, model = min(candidates, key=lambda item: paired_error(item[2](x[val]), y[val], unit[val])['macro'])
        selected[name] = dict(alpha=alpha, rank=rank)
        models[name] = model
        for candidate_alpha, candidate_rank, candidate_model in candidates:
            if candidate_rank is None:
                np.testing.assert_allclose(candidate_model(x[test]), fit(x[train], y[train], candidate_alpha, min(x[train].shape))(x[test]), atol=1e-10)

    x_test, y_test, units = x[test], y[test], unit[test]
    predictions = {name: model(x_test) for name, model in models.items()}
    scores = {name: paired_error(pred, y_test, units) for name, pred in predictions.items()}
    rng = np.random.default_rng(1729)
    test_experiment = experiment[test]
    strata = [np.flatnonzero(test_experiment == e) for e in np.unique(test_experiment)]
    movable = np.concatenate([group for group in strata if len(group) > 1])
    permuted = {name: [] for name in ['ridge', 'reduced_rank_ridge', 'average_change']}
    assert len(movable) > 0
    matched_scores = {name: paired_error(pred[movable], y_test[movable], units[movable])
                      for name, pred in predictions.items()}
    for _ in range(256):
        perm = np.arange(len(x_test))
        for group in strata:
            order = rng.permutation(group)
            perm[order] = np.roll(order, 1)
        assert np.all(perm[movable] != movable)
        for name in permuted:
            permuted[name].append(paired_error(predictions[name][perm[movable]], y_test[movable], units[movable])['macro'])
    return {'selected': selected, 'scores': scores, 'matched_scores': matched_scores,
            'permutable_rows': len(movable), 'stratum_sizes': [len(g) for g in strata],
            'permuted_macro_quantiles': {k: np.quantile(v, [0.025, 0.5, 0.975]).tolist() for k, v in permuted.items()}}


def time_tail(mean, counts, split, unit):
    complete = (counts[:, :3] >= 10).all(1)
    train, test = complete & (split == 'train'), complete & (split == 'test')
    val = complete & (split == 'validation')
    history = mean[train, :3]
    reference = history.mean(0)
    future_reference = reference[2] + (reference[2]-reference[0])/2
    source_offset = mean[test, 2] - reference[2]
    offsets = history - reference
    incoming = np.concatenate((offsets[:, 0], offsets[:, 1]))
    outgoing = np.concatenate((offsets[:, 1], offsets[:, 2]))
    predict_offset = fit(incoming, outgoing, alpha=1., rank=8)
    learned_offset = predict_offset(source_offset)
    predictions = {
        'persistence': mean[test, 2],
        'future_reference_only': np.broadcast_to(future_reference, source_offset.shape),
        'future_reference_plus_persisted_offset': future_reference + source_offset,
        'future_reference_plus_learned_offset': future_reference + learned_offset,
    }
    # Day 3 appears only in scoring, including the descriptive held-component reference.
    target = mean[test, 3]
    units = unit[test]
    scores = {name: paired_error(pred, target, units) for name, pred in predictions.items()}
    shrinkage = {
        weight: paired_error(mean[test, 2] + weight*(future_reference-reference[2]), target, units)
        for weight in (.25, .5, .75)
    }
    diagnostic = {}
    for group in np.unique(units):
        here = units == group
        oracle_reference = target[~here].mean(0)
        error_ref = future_reference - oracle_reference
        error_off = learned_offset[here] - (target[here] - oracle_reference)
        terms = [float(np.mean(error_ref**2)), float(np.mean(error_off**2)),
                 float(2*np.mean(error_ref*error_off))]
        direct = float(np.mean((predictions['future_reference_plus_learned_offset'][here]-target[here])**2))
        np.testing.assert_allclose(sum(terms), direct, atol=1e-12)
        diagnostic[group] = dict(terms=terms, total_mse=direct,
                                 companion_reference_rmse=float(np.sqrt(np.mean((oracle_reference+learned_offset[here]-target[here])**2))))
    return {'n_train': int(train.sum()), 'n_test': int(test.sum()), 'scores': scores,
            'historical_validation_rows': int(val.sum()),
            'shrinkage_test_sensitivity': shrinkage,
            'reference_offset_error': diagnostic}


def query(design, row, y, epsilon, limit=None):
    u, s, v = np.linalg.svd(design, full_matrices=False)
    keep = s > 1e-9*s[0]
    basis = v[keep]
    residual = row - row @ basis.T @ basis
    pseudo = (basis.T / s[keep]) @ u[:, keep].T
    fitted = pseudo @ y
    slack = epsilon**2 - np.linalg.norm(y - design @ fitted)**2
    assert slack >= 0
    amplification = np.linalg.norm(row @ pseudo)
    missing = np.linalg.norm(residual)
    radius = np.sqrt(slack) * amplification
    if limit is None and missing > 1e-10:
        interval = None
    else:
        radius += missing * (limit or 0)
        center = row @ fitted
        interval = [float(center-radius), float(center+radius)]
    return dict(rank=int(keep.sum()), relative_residual=float(missing/np.linalg.norm(row)),
                noise_amplification=float(amplification), interval=interval)


def counterexamples():
    # Three SCMs have a common observational N(0, [[1,rho],[rho,1]]).
    rho = 0.8
    covariance_forward = np.array([[1., 0.], [rho, np.sqrt(1-rho*rho)]])
    covariance_reverse = np.array([[rho, np.sqrt(1-rho*rho)], [1., 0.]])
    confounded = np.array([[np.sqrt(rho), np.sqrt(1-rho), 0.], [np.sqrt(rho), 0., np.sqrt(1-rho)]])
    for factor in (covariance_forward, covariance_reverse, confounded):
        np.testing.assert_allclose(factor @ factor.T, [[1., rho], [rho, 1.]])
    # Synthetic graph exposure (own treatment, neighboring treatment).
    uniform = np.array([[0., 0.], [1., 1.]])
    diversified = np.array([[0., 0.], [1., 1.], [1., 0.], [0., 1.]])
    theta = np.array([0.3, 0.5])
    alternate = np.array([0.7, 0.1])
    np.testing.assert_allclose(uniform @ theta, uniform @ alternate)
    result = {}
    for name, design in [('uniform', uniform), ('distinct', diversified), ('weak', np.diag([1., 0.001]))]:
        for label, row in [('joint', np.array([1., 1.])), ('neighbor', np.array([0., 1.]))]:
            result[f'{name}_{label}'] = query(design, row, design @ theta, .01)
    result['uniform_neighbor_with_null_bound'] = query(uniform, np.array([0., 1.]), uniform@theta, .01, .5)
    assert result['uniform_neighbor']['interval'] is None
    assert result['distinct_neighbor']['interval'][0] < theta[1] < result['distinct_neighbor']['interval'][1]
    assert np.isclose(result['weak_neighbor']['noise_amplification'], 1000)
    return {'observational_correlation': rho, 'intervention_mean_when_a_is_one': {'forward': rho, 'reverse': 0, 'common_cause': 0},
            'spatial_query_designs': result}


if __name__ == '__main__':
    panel = HERE / 'cuomo_means.npz'
    with np.load(panel, allow_pickle=False) as f:
        mean, split, unit, experiment, counts = [f[k] for k in ('mean', 'split', 'unit', 'experiment', 'cells')]
    receipt = {'panel_sha256': hashlib.sha256(panel.read_bytes()).hexdigest(),
               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'numpy': np.__version__, 'panel': list(mean.shape),
               'split_rows': {name: int((split == name).sum()) for name in np.unique(split)},
               'split_components': {name: int(len(np.unique(unit[split == name]))) for name in np.unique(split)},
               'known_endpoint': known_endpoint(mean, split, unit, experiment),
               'time_tail': time_tail(mean, counts, split, unit), 'synthetic': counterexamples()}
    (HERE / 'result.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    for task in ('known_endpoint', 'time_tail'):
        print(task, {k: round(v['macro'], 5) for k,v in receipt[task]['scores'].items()})
