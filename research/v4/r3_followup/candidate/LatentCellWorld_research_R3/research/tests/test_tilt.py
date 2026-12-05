"""Executable research tests: python -m unittest discover -s work/celcomen_math -v."""
import json
import unittest

import numpy as np

from lcw_research.tilt import check_target_convex_hull, finite_support_tilt, fit_training_field, gaussian_tilt


class ExponentialTiltTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-1.0, -0.5], [0.5, -1.0], [1.2, 0.2], [0.1, 1.4], [-0.7, 0.8]])
        self.r = np.array([0.10, 0.25, 0.15, 0.30, 0.20])

    def test_weighted_fluctuation_response_finite_difference(self):
        h = np.array([0.3, -0.2])
        actual = finite_support_tilt(self.x, h, self.r)
        eps = 1e-5
        jac = np.column_stack([
            (finite_support_tilt(self.x, h + eps * np.eye(2)[j], self.r).mean
             - finite_support_tilt(self.x, h - eps * np.eye(2)[j], self.r).mean) / (2 * eps)
            for j in range(2)
        ])
        np.testing.assert_allclose(jac, actual.covariance, rtol=1e-8, atol=1e-9)
        grad_log_z = np.array([
            (finite_support_tilt(self.x, h + eps * np.eye(2)[j], self.r).log_partition
             - finite_support_tilt(self.x, h - eps * np.eye(2)[j], self.r).log_partition) / (2 * eps)
            for j in range(2)
        ])
        np.testing.assert_allclose(grad_log_z, actual.mean, rtol=1e-8, atol=1e-9)

    def test_same_mean_different_heterogeneity_changes_response(self):
        homogeneous = np.ones((2, 2))
        heterogeneous = np.array([[0.2, 1.8], [1.8, 0.2]])
        np.testing.assert_array_equal(homogeneous.mean(0), heterogeneous.mean(0))
        h = np.array([0.3, -0.2])
        mean_a = finite_support_tilt(homogeneous, h).mean
        mean_b = finite_support_tilt(heterogeneous, h).mean
        self.assertGreater(np.linalg.norm(mean_a - mean_b), 0.1)

    def test_zero_field_exact_identity_and_zero_base_support(self):
        r = np.array([0.1, 0.0, 0.2, 0.3, 0.4])
        out = finite_support_tilt(self.x, np.zeros(2), r)
        expected = (r / r.max()) / (r / r.max()).sum()
        np.testing.assert_array_equal(out.weights, expected)
        # The implementation centers around a support point before summing.
        # Different operation order can move the final mean by one float64 ULP.
        np.testing.assert_allclose(out.mean, expected @ self.x, rtol=0, atol=4e-16)
        self.assertEqual(out.log_partition, 0.0)
        self.assertEqual(out.weights[1], 0.0)
        self.assertAlmostEqual(out.importance_ess_fraction, 1.0)
        tilted = finite_support_tilt(self.x, np.array([1e3, -1e3]), r)
        self.assertEqual(tilted.weights[1], 0.0)
        self.assertAlmostEqual(tilted.weights.sum(), 1.0)
        self.assertTrue(np.isfinite(tilted.log_partition))

    def test_outside_support_rejected_even_with_ridge(self):
        fit = fit_training_field(self.x, np.array([10.0, 10.0]), self.r, ridge=1.0)
        self.assertEqual(fit.status, "blocked_outside_support")
        self.assertIsNone(fit.field)
        self.assertFalse(fit.optimization_converged)

    def test_boundary_is_not_a_finite_moment_fit(self):
        fit = fit_training_field(self.x, self.x[2], self.r)
        self.assertEqual(fit.status, "blocked_boundary_or_near_boundary")
        self.assertIsNone(fit.field)

    def test_constant_statistics_are_nonidentifiable(self):
        fit = fit_training_field(np.full((7, 2), 0.1), np.full(2, 0.1))
        self.assertTrue(fit.optimization_converged)
        self.assertFalse(fit.field_identifiable)
        self.assertEqual(fit.hull.affine_rank, 0)
        self.assertEqual(fit.tilt.covariance_rank, 0)
        self.assertIn("nonidentifiable", fit.status)
        np.testing.assert_array_equal(fit.tilt.covariance, np.zeros((2, 2)))

    def test_fit_recovers_training_field_inside_hull(self):
        truth = np.array([0.35, -0.22])
        target = finite_support_tilt(self.x, truth, self.r).mean
        fit = fit_training_field(self.x, target, self.r)
        self.assertTrue(fit.optimization_converged, fit.to_dict())
        self.assertTrue(fit.field_identifiable)
        self.assertTrue(fit.exact_moment_match)
        np.testing.assert_allclose(fit.field, truth, atol=2e-6)

    def test_regularized_field_reports_shifted_moment_equation(self):
        target = finite_support_tilt(self.x, np.array([0.8, -0.3]), self.r).mean
        fit = fit_training_field(self.x, target, self.r, ridge=0.2)
        self.assertTrue(fit.optimization_converged, fit.to_dict())
        self.assertFalse(fit.exact_moment_match)
        np.testing.assert_allclose(fit.tilt.mean - target + 0.2 * fit.field, 0, atol=1e-7)

    def test_reduced_rank_is_not_original_parameter_identification(self):
        x = np.array([[-1.0, -2.0], [0.0, 0.0], [1.0, 2.0]])
        target = finite_support_tilt(x, np.array([0.2, 0.4])).mean
        fit = fit_training_field(x, target)
        self.assertTrue(fit.optimization_converged, fit.to_dict())
        self.assertFalse(fit.field_identifiable)
        self.assertEqual(fit.status, "converged_reduced_rank")
        self.assertEqual(fit.hull.affine_rank, 1)
        np.testing.assert_allclose(fit.tilt.mean, target, atol=1e-7)
        outside = fit_training_field(x, np.array([0.0, 0.5]))
        self.assertEqual(outside.hull.status, "outside_affine_hull")

    def test_hull_cap_does_not_subsample_then_claim_membership(self):
        hull = check_target_convex_hull(self.x, self.r @ self.x, self.r, max_points=3)
        self.assertEqual(hull.status, "unverified_point_budget")
        fit = fit_training_field(self.x, self.r @ self.x, self.r, hull_max_points=3)
        self.assertEqual(fit.status, "blocked_unverified_support")

    def test_test_targets_are_not_allowed(self):
        with self.assertRaises(ValueError):
            fit_training_field(self.x, np.zeros(2), data_role="test")

    def test_json_outputs_use_no_nonstandard_infinity(self):
        out = finite_support_tilt(np.ones((3, 2)), np.zeros(2))
        json.dumps(out.to_dict(), allow_nan=False)
        self.assertIsNone(out.to_dict()["covariance_condition_number"])

    def test_gaussian_linear_and_zero_field(self):
        mean = np.array([1.0, 2.0])
        cov = np.array([[2.0, 0.3], [0.3, 1.0]])
        zero = gaussian_tilt(mean, cov, np.zeros(2))
        np.testing.assert_array_equal(zero.mean, mean)
        np.testing.assert_array_equal(zero.covariance, cov)
        self.assertEqual(zero.log_partition, 0.0)
        field = np.array([0.1, -0.2])
        out = gaussian_tilt(mean, cov, field)
        np.testing.assert_allclose(out.mean, mean + cov @ field)
        np.testing.assert_array_equal(out.covariance, cov)

    def test_gaussian_quadratic_precision_constraint(self):
        mean = np.array([0.4, -0.2])
        cov = np.diag([2.0, 1.0])
        h = np.array([0.1, 0.3])
        q = np.diag([0.1, -0.2])
        out = gaussian_tilt(mean, cov, h, q)
        precision = np.linalg.inv(cov) - q
        expected_cov = np.linalg.inv(precision)
        expected_mean = expected_cov @ (np.linalg.solve(cov, mean) + h)
        np.testing.assert_allclose(out.mean, expected_mean)
        np.testing.assert_allclose(out.covariance, expected_cov)
        with self.assertRaisesRegex(ValueError, "not normalizable"):
            gaussian_tilt(mean, cov, h, np.eye(2))
        with self.assertRaisesRegex(ValueError, "positive definite"):
            gaussian_tilt(mean, np.zeros((2, 2)), h)


if __name__ == "__main__":
    unittest.main(verbosity=2)
