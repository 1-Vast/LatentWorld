"""Test recovery, transfer and nonidentifiability in an abstract linear system."""
import json

import numpy as np


A = np.array([[0.35, 0.30, 0], [-0.20, 0.48, 0.40], [0.24, 0, 0.55]])
B = np.array([[0.40, -0.20], [0.10, 0.45], [-0.45, 0.20]])
K = np.array([[0.7, -.1, .4], [-.4, .5, .2]])
PERMUTATION = np.array([2, 0, 1])
SEEDS = (7, 17, 29, 41, 53)


def design(state, action):
    return np.column_stack((state, action))


def rmse(predicted, actual):
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


def trial(seed, independent_action, samples=512):
    rng = np.random.default_rng(seed)
    state = rng.normal(size=(samples, 3))
    varied_action = rng.normal(size=(samples, 2))
    action = state @ K.T + independent_action * varied_action
    response = state @ A.T + action @ B.T + rng.normal(0, 0.05, state.shape)
    features = design(state, action)
    coefficients, _, rank, singular = np.linalg.lstsq(features, response, rcond=None)
    learnt = coefficients[:3].T

    test_state = rng.normal(size=(samples, 3)) + np.array([0.4, -0.6, 0.3])
    test_action = -test_state @ K.T + rng.normal(0, 1.2, (samples, 2))
    truth = test_state @ A.T + test_action @ B.T
    diagonal = np.diag(np.diag(learnt))
    off_diagonal = learnt - diagonal
    shuffled = diagonal + off_diagonal[np.ix_(PERMUTATION, PERMUTATION)]
    rmse_by_arm = {'full': rmse(design(test_state, test_action) @ coefficients, truth)}
    alternatives = [('interaction_removed', diagonal), ('interaction_shuffled', shuffled)]
    for name, operator in alternatives:
        refitted_action = np.linalg.lstsq(action, response - state @ operator.T, rcond=None)[0]
        rmse_by_arm[name] = rmse(test_state @ operator.T + test_action @ refitted_action, truth)
    action_only = np.linalg.lstsq(action, response, rcond=None)[0]
    rmse_by_arm['action_only'] = rmse(test_action @ action_only, truth)
    return {'seed': seed, 'independent_action_scale': independent_action, 'design_rank': int(rank),
            'smallest_over_largest_singular': float(singular[-1] / singular[0]),
            'train_rmse': rmse(features @ coefficients, response),
            'relative_operator_error': float(np.linalg.norm(learnt - A) / np.linalg.norm(A)),
            'heldout_noiseless_rmse': rmse_by_arm}


def counterexamples():
    state = np.array([[1., 0., 0.], [0., 2., 3.]])
    action = state @ K.T
    shift = np.array([[.3, -.6], [.5, .4], [-.2, .1]])
    alternative_a, alternative_b = A - shift @ K, B + shift
    observed = state @ A.T + action @ B.T
    alternative = state @ alternative_a.T + action @ alternative_b.T
    assert np.allclose(observed, alternative)

    points = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    clockwise = np.roll(points, 1, axis=0)
    counterclockwise = np.roll(points, -1, axis=0)
    assert sorted(map(tuple, clockwise)) == sorted(map(tuple, counterclockwise))
    return {'confounded_input_max_difference': float(np.max(abs(observed - alternative))),
            'independent_zero_input_pair_rmse': rmse(state @ A.T, state @ alternative_a.T),
            'unpaired_rotations_endpoint_multiset_equal': True,
            'paired_rotations_rmse': rmse(clockwise, counterclockwise)}


def environment_exchange(seed, changed_rule):
    """Fit independently, then swap only the coefficient on neighbor differences."""
    rng = np.random.default_rng(seed)
    centers = (-1.0, 1.2)
    strengths = (0.8, 1.6 if changed_rule else 0.8)
    data = []
    for center, strength in zip(centers, strengths):
        state = rng.normal(center, 1.0, (512, 2))
        own_state = state[:, 0] - center
        neighbor_difference = state[:, 1] - state[:, 0]
        features = np.column_stack((own_state, neighbor_difference))
        truth = features @ np.array([-0.5, strength])
        data.append((features, truth))
    fitted = [np.linalg.lstsq(features[:256], truth[:256] + rng.normal(0, .1, 256), rcond=None)[0]
              for features, truth in data]
    arms = {}
    for index, (features, truth) in enumerate(data):
        own = fitted[index]
        swapped = np.array([own[0], fitted[1 - index][1]])
        arms[str(index)] = {'estimated_neighbor': float(own[1]),
                            'within_environment_rmse': rmse(features[256:] @ own, truth[256:]),
                            'exchanged_neighbor_rmse': rmse(features[256:] @ swapped, truth[256:])}
    return {'seed': seed, 'true_neighbor': strengths, 'heldout': arms}


if __name__ == '__main__':
    results = [trial(seed, scale) for scale in (1., .05, 0.) for seed in SEEDS]
    assert {row['design_rank'] for row in results if row['independent_action_scale'] == 0} == {3}
    assert {row['design_rank'] for row in results if row['independent_action_scale'] > 0} == {5}
    assert all(row['heldout_noiseless_rmse']['full'] < row['heldout_noiseless_rmse']['interaction_shuffled']
               for row in results if row['independent_action_scale'] == 1)
    exchange = {case: [environment_exchange(seed, changed) for seed in SEEDS]
                for case, changed in [('shared_rule', False), ('changed_rule', True)]}
    print(json.dumps({'trials': results, 'counterexamples': counterexamples(),
                      'environment_exchange': exchange}, indent=2, allow_nan=False))
