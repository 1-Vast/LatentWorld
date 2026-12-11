"""Run controlled and retrospective R7 evaluations from the installed source tree."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from fixture import fixture, rollout

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))
from src.world import AffinePopulationTransition


def error(predicted, actual):
    return float(np.linalg.norm(predicted - actual, axis=-1).max())


def controlled(seed):
    basis, state, action, target, initial, actions, ref, first, second, forcing, offset = fixture(seed)
    capture = AffinePopulationTransition(state @ basis, action, target @ basis)
    query = initial @ basis
    absolute = capture.rollout(query, actions, null_bound=2.)
    contrast = capture.rollout(query, actions, reference_initial=query, reference_actions=ref)
    np.testing.assert_array_equal(absolute['supported_prefix'], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(contrast['supported_prefix'], [1] * len(actions))
    assert np.isnan(absolute['prediction'][1:]).all()
    worlds = [rollout(initial, actions, w, forcing, offset) @ basis for w in (first, second)]
    effects = [trace - rollout(initial, ref, w, forcing, offset) @ basis
               for trace, w in zip(worlds, (first, second))]
    np.testing.assert_allclose(absolute['prediction'][0], worlds[0][0], atol=1e-12)
    np.testing.assert_allclose(contrast['prediction'], effects[0], atol=1e-12)
    np.testing.assert_allclose(effects[0], effects[1], atol=1e-12)

    # Add a reference observation with the missing starting coordinate excited.
    probe = np.array([0., 0., 1.])
    x2 = np.vstack((state, probe))
    u2 = np.vstack((action, [[0.]]))
    updated = AffinePopulationTransition(x2 @ basis, u2, (x2 @ first + u2 @ forcing + offset) @ basis)
    repaired = updated.rollout(query, actions)
    np.testing.assert_array_equal(repaired['supported_prefix'], [1] * len(actions))
    np.testing.assert_allclose(repaired['prediction'], worlds[0], atol=1e-12)

    # Exercise the equal-action design from the preceding Celcomen review.
    varying = state[:, :1]
    policy = 2 * varying
    endpoint = .6 * varying + .4 * policy
    confounded = AffinePopulationTransition(varying, policy, endpoint)
    separated = AffinePopulationTransition(np.vstack((varying, varying)),
                                           np.vstack((policy, np.zeros_like(policy))),
                                           np.vstack((endpoint, .6 * varying)))
    delta = dict(reference_initial=[0.], reference_actions=[[0.]])
    assert not confounded.rollout([0.], [[1.]], **delta)['supported_prefix'][0]
    assert separated.rollout([0.], [[1.]], **delta)['supported_prefix'][0]
    np.testing.assert_allclose(separated.rollout([0.], [[1.]], **delta)['prediction'], [[.4]])

    # Each simulated alternative operator is fixed through all five steps.
    rng = np.random.default_rng(seed + 500)
    _, singular, right = np.linalg.svd(np.column_stack((state, action, np.ones(len(state)))), full_matrices=False)
    fitted_bound, null_bound = .05, 1.2
    enclosed = capture.rollout(query, actions, fitted_error=fitted_bound, null_bound=null_bound)
    effect_bound = capture.rollout(query, actions, **dict(reference_initial=query, reference_actions=ref),
                                   fitted_error=fitted_bound, null_bound=null_bound)
    nominal = np.linalg.pinv(np.column_stack((state, action, np.ones(len(state))))) @ target
    ratios = []
    for _ in range(64):
        identified = rng.normal(size=(4, 3))
        identified *= fitted_bound / np.linalg.norm(identified)
        unseen = rng.normal(size=(1, 3))
        unseen *= null_bound / np.linalg.norm(unseen)
        candidate = nominal + right[:4].T @ (identified / singular[:4, None]) + right[4:].T @ unseen
        predicted = rollout(initial, actions, candidate[:3], candidate[3:4], candidate[-1]) @ basis
        difference = predicted - rollout(initial, ref, candidate[:3], candidate[3:4], candidate[-1]) @ basis
        for actual, result in ((predicted, enclosed), (difference, effect_bound)):
            deviations = np.linalg.norm(actual - result['nominal'], axis=1)
            ratios.append(float(np.max(deviations / result['error_radius'])))
            assert np.all(deviations <= np.asarray(result['error_radius']) + 1e-12)
    return {'rank': capture.rank, 'repaired_rank': updated.rank,
            'first_unsupported_step': int(np.flatnonzero(~absolute['supported_prefix'])[0]+1),
            'absolute_gap_step_5': error(worlds[0][-1], worlds[1][-1]),
            'max_nominal_error': max(error(absolute['nominal'], trace) for trace in worlds),
            'contrast_error_max': max(error(contrast['prediction'], trace) for trace in effects),
            'repaired_error_max': error(repaired['prediction'], worlds[0]),
            'static_policy_design_rank': confounded.rank, 'reference_design_rank': separated.rank,
            'envelope_max_error_fraction': max(ratios)}


def retrospective(history, query, target, start, end, coordinates=8):
    # PCA is fit on source stages of the available training edges only.
    source, future = history[:, start], history[:, end]
    center = source.mean(0)
    basis = np.linalg.svd(source-center, full_matrices=False)[2][:coordinates].T
    sources, targets = (source-center) @ basis, (future-center) @ basis
    trained = AffinePopulationTransition(sources, np.empty((len(source), 0)), targets)
    calls = [trained.rollout((row-center) @ basis, np.empty((1, 0))) for row in query]
    # Retain the expression complement of the source as a matched persistence term.
    nominal = np.concatenate([call['nominal'] for call in calls])
    expressed = query + (nominal - (query-center) @ basis) @ basis.T
    score = lambda values: float(np.sqrt(np.mean((values-target)**2, axis=1)).mean())
    return {'populations_train': len(source), 'populations_test': len(query), 'rank': trained.rank,
            'columns': trained.state_dim+1, 'support_fraction': float(np.mean([c['supported_prefix'][0] for c in calls])),
            'train_latent_rmse': trained.fit_residual / np.sqrt(targets.size),
            'affine_nominal_rmse': score(expressed), 'persistence_rmse': score(query),
            'training_edge_average_change_rmse': score(query + (future-source).mean(0))}


def main():
    research = PROJECT/'research'
    cuomo_path = research/'v5/causal_queries/cuomo_means.npz'
    jerber_path = research/'v5/r6_iterations/future/jerber_means.npz'
    metadata = research/'v4/r3_followup/observational/evidence/observed_summary.json'
    with np.load(cuomo_path, allow_pickle=False) as data:
        mean, counts, unit, split = [data[key] for key in ('mean','cells','unit','split')]
    has_history = (counts[:, :3] >= 10).all(1)
    train = has_history & (split == 'train')
    test = has_history & (split == 'test')
    results = {
        'Cuomo_Day3_global_tail': {group: retrospective(mean[train], mean[test & (unit == group), 2],
                                       mean[test & (unit == group), 3], 1, 2) for group in np.unique(unit[test])}
    }
    donors = {record['donor_id'] for record in json.loads(metadata.read_text())['records']}
    with np.load(jerber_path, allow_pickle=False) as data:
        mean, counts, unit, raw_codes = [data[key] for key in ('mean','counts','unit','donor')]
    codes = [re.fullmatch(r'HPSI\d+i-([a-z]{4})_\d+', value, re.I)[1].lower() for value in raw_codes]
    has_history = (counts >= 10).all(1)
    for label, mask in [('all', has_history), ('shared_codes_removed', has_history & ~np.isin(codes, list(donors)))]:
        results['Jerber_D52_known_endpoint_'+label] = {
            group: retrospective(mean[mask & (unit != group)], mean[mask & (unit == group), 1],
                                         mean[mask & (unit == group), 2], 1, 2)
            for group in np.unique(unit[mask])}
        # Transfer one application across 19-day and 22-day intervals as a
        # stress test of the equal-step assumption. D52 is used only to score.
        results['Jerber_D52_tail_unequal_duration_'+label] = {
            group: retrospective(mean[mask & (unit != group), :2], mean[mask & (unit == group), 1],
                                 mean[mask & (unit == group), 2], 0, 1)
            for group in np.unique(unit[mask])}
    inputs = [cuomo_path, jerber_path, metadata, PROJECT/'src/world/transition.py', HERE/'run.py', HERE/'fixture.py']
    result = {'controlled': {str(seed): controlled(seed) for seed in (103, 219, 541, 793, 997, 1337)},
              'retrospective': results, 'numpy': np.__version__,
              'hashes': {str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    (HERE/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
