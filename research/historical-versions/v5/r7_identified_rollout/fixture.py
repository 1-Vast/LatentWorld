"""Known-truth development fixture for a shared affine population transition."""
import numpy as np


def fixture(seed):
    rng = np.random.default_rng(seed)
    # Rotated state basis. The first two coordinates have observations,
    # but the third coordinate's transition remains free until calibration.
    basis = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    state_op = np.array([[.72, 0., 0.], [0., .61, .7], [0., 0., .8]])
    alternative = state_op.copy()
    alternative[2] = [0., 1.4, -.6]
    forcing = np.array([[.7, 0., 0.]])
    offset = np.array([.13, 0., 0.])
    state = rng.normal(size=(48, 3))
    state[:, 2] = 0.
    action = rng.normal(size=(48, 1))
    next_state = state @ state_op + action @ forcing + offset
    np.testing.assert_allclose(next_state, state @ alternative + action @ forcing + offset)
    initial = np.array([.3, .9, 0.])
    request = rng.normal(size=(5, 1))
    reference = np.zeros_like(request)
    return basis, state, action, next_state, initial, request, reference, state_op, alternative, forcing, offset


def rollout(initial, action, operator, forcing, offset):
    states = []
    for value in action:
        initial = initial @ operator + value @ forcing + offset
        states.append(initial)
    return np.stack(states)


if __name__ == '__main__':
    gaps = []
    for seed in (13, 31, 79):
        basis, x, a, y, z, action, reference, first, second, b, c = fixture(seed)
        trace1, trace2 = [rollout(z, action, w, b, c) for w in (first, second)]
        contrasting = [trace - rollout(z, reference, w, b, c) for trace, w in zip((trace1, trace2), (first, second))]
        np.testing.assert_allclose(*contrasting, atol=1e-12)
        gaps.append(float(np.linalg.norm(trace1[-1]-trace2[-1])))
    print(gaps)
