import unittest
import numpy as np
from lcw_mechanism.evaluation.distribution import (energy_distance, mmd_rbf, sliced_wasserstein_1, weighted_moments, support_diagnostics, EvaluationSpec, evaluate_populations)
from lcw_research.transport import balanced_sinkhorn, barycentric_projection, SinkhornConvergenceError
class TransportTests(unittest.TestCase):
    def test_unequal_weighted_marginals_and_zero_mass(self):
        cost=np.array([[0.,1.,4.],[4.,1.,0.],[8.,2.,1.]])
        r=balanced_sinkhorn(cost,source_weights=[.3,.7,0],target_weights=[.2,.3,.5],epsilon=.5)
        np.testing.assert_allclose(r.plan.sum(axis=1),[.3,.7,0],atol=1e-9)
        np.testing.assert_allclose(r.plan.sum(axis=0),[.2,.3,.5],atol=1e-9)
        self.assertTrue(r.converged)
        b=barycentric_projection(r,[[0.],[1.],[2.]])
        self.assertTrue(np.isnan(b[2,0]))
        self.assertTrue(np.isfinite(b[:2]).all())

    def test_independent_plan_when_cost_zero(self):
        r=balanced_sinkhorn(np.zeros((2,3)),source_weights=[.25,.75],target_weights=[.2,.3,.5])
        np.testing.assert_allclose(r.plan,np.outer([.25,.75],[.2,.3,.5]),atol=1e-12)

    def test_forbidden_edges_respected(self):
        mask=np.eye(2,dtype=bool)
        r=balanced_sinkhorn(np.zeros((2,2)),support_mask=mask)
        np.testing.assert_array_equal(r.plan,[[.5,0],[0,.5]])

    def test_infeasible_support_fails_explicitly(self):
        # Each row and column has an edge, but diagonal support cannot match these marginals.
        with self.assertRaises(SinkhornConvergenceError):
            balanced_sinkhorn(np.zeros((2,2)),source_weights=[.2,.8],target_weights=[.5,.5],
                              support_mask=np.eye(2,dtype=bool),max_iterations=50)
        r=balanced_sinkhorn(np.zeros((2,2)),source_weights=[.2,.8],target_weights=[.5,.5],
                            support_mask=np.eye(2,dtype=bool),max_iterations=50,return_on_failure=True)
        self.assertFalse(r.converged)
        with self.assertRaises(ValueError): barycentric_projection(r,[[0.],[1.]])

    def test_small_epsilon_log_stability(self):
        r=balanced_sinkhorn(np.array([[0.,100.],[100.,0.]]),epsilon=.001)
        np.testing.assert_allclose(r.plan,np.diag([.5,.5]),atol=1e-12)
        self.assertTrue(np.isfinite(r.regularized_objective))

    def test_invalid_costs(self):
        for cost in ([[np.nan]], [[-1.]], [[np.inf]]):
            with self.assertRaises(ValueError): balanced_sinkhorn(cost)
