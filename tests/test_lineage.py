import numpy as np
import pytest

from src.world import CloneFateReference


def test_joint_fate_matches_the_upstream_marginal_and_all_sample_sizes():
    ref = CloneFateReference.fit([[94, 5, 1], [1, 95, 4], [2, 8, 90]])
    p = np.array([.6, .3, .1])
    state = ref.condition(p)
    np.testing.assert_allclose(state.marginal(), p, atol=1e-10)
    joint = state.pair()
    np.testing.assert_allclose(joint.sum(1), p, atol=1e-10)
    triple = np.einsum("c,ci,cj,ck->ijk", state.weights, state.components, state.components, state.components)
    np.testing.assert_allclose(triple.sum(2), joint, atol=1e-12)
    assert joint.trace() > p @ p
    n = 8
    draws = state.sample_counts(n, 30000, np.random.default_rng(730))
    np.testing.assert_array_equal(draws.sum(1), np.full(len(draws), n))
    both = ((draws.T @ draws) - np.diag(draws.sum(0))) / (len(draws)*n*(n-1))
    np.testing.assert_allclose(both, joint, atol=.012)


def test_zero_and_unseen_fates_and_equal_clone_weights():
    ref = CloneFateReference.fit([[5, 0, 0], [0, 1, 0]], shrinkage=0, background_weight=0)
    rescaled = CloneFateReference.fit([[500, 0, 0], [0, 12, 0]], shrinkage=0, background_weight=0)
    for p in ([.85, 0, .15], [0, 0, 1]):
        state = ref.condition(p)
        np.testing.assert_allclose(state.marginal(), p, atol=1e-10)
        np.testing.assert_allclose(state.pair(), rescaled.condition(p).pair(), atol=1e-12)
        assert (state.sample_counts(3, 10, np.random.default_rng(4))[:,1] == 0).all()
    with pytest.raises(ValueError):
        ref.condition([.2,.3,.9])
    with pytest.raises(ValueError):
        CloneFateReference.fit([[0, 0]])
