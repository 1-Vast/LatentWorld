import unittest
import numpy as np
from lcw_mechanism.evaluation.distribution import (energy_distance, mmd_rbf, sliced_wasserstein_1, weighted_moments, support_diagnostics, EvaluationSpec, evaluate_populations)
class MetricsTests(unittest.TestCase):
    def test_weighted_representations_of_same_measure_are_zero(self):
        x = np.array([[0.], [2.]])
        y = np.array([[0.], [0.], [2.]])
        wx, wy = [0.3, 0.7], [0.1, 0.2, 0.7]
        self.assertAlmostEqual(energy_distance(x,y,wx,wy),0.,places=12)
        self.assertAlmostEqual(mmd_rbf(x,y,bandwidth=1,x_weights=wx,y_weights=wy),0.,places=12)
        self.assertAlmostEqual(sliced_wasserstein_1(x,y,directions=[[1.]],x_weights=wx,y_weights=wy),0.,places=12)

    def test_analytic_energy_and_mmd(self):
        self.assertAlmostEqual(energy_distance([[0.],[2.]],[[1.]]),1.)
        self.assertAlmostEqual(mmd_rbf([[0.]],[[1.]],bandwidth=1.),2-2*np.exp(-0.5))

    def test_u_can_be_negative_and_dependent_draws_rejected(self):
        kwargs=dict(estimator="u",x_sampling="iid",y_sampling="iid",
                    independent_groups=True,weights_exogenous=True)
        self.assertAlmostEqual(energy_distance([[0.],[2.]],[[0.],[2.]],**kwargs),-2.)
        self.assertLess(mmd_rbf([[0.],[2.]],[[0.],[2.]],bandwidth=1.,**kwargs),0.)
        kwargs["x_sampling"]="dependent"
        with self.assertRaises(ValueError):
            energy_distance([[0.],[2.]],[[0.],[2.]],**kwargs)

    def test_unequal_weighted_wasserstein(self):
        # x=delta_0, y=.25 delta_1+.75 delta_3: expected |Y|=2.5.
        self.assertAlmostEqual(sliced_wasserstein_1([[0.]],[[1.],[3.]],directions=[[1.]],y_weights=[.25,.75]),2.5)

    def test_mean_rmse_misses_heterogeneity(self):
        spec=EvaluationSpec.fit_training(np.array([[0.,0.],[1.,2.],[3.,4.]]),training_id="train_hash",n_projections=8)
        result=evaluate_populations([[1.,1.],[1.,1.]],[[0.,2.],[2.,0.]],spec=spec)
        self.assertEqual(result["metrics"]["mean_rmse"],0.)
        self.assertGreater(result["metrics"]["energy_v"],0.)
        self.assertGreater(result["metrics"]["covariance_rmse"],0.)

    def test_support_violation_is_retained_not_clipped(self):
        x=np.array([[-1.,1.],[2.,3.]])
        d=support_diagnostics(x,weights=[.25,.75])
        self.assertEqual(d["minimum"],-1.)
        self.assertEqual(d["weighted_fraction_values_below_support"],.125)
        self.assertFalse(d["within_support"])
        self.assertEqual(x[0,0],-1.)

    def test_common_measurement_mask_and_large_offset(self):
        x=np.array([[1e12, np.nan],[1e12+1,np.nan]])
        y=np.array([[1e12+2,np.nan]])
        self.assertAlmostEqual(energy_distance(x,y,feature_mask=np.array([True,False])),2.5)
        with self.assertRaises(ValueError): energy_distance(x,y)
        with self.assertRaises(ValueError): energy_distance(x,y,feature_mask=np.array([[True,False],[True,True]]))

    def test_frozen_training_geometry_and_centered_diagnostic(self):
        x=np.array([[0.,1.],[2.,3.],[4.,2.]])
        with self.assertRaises(ValueError):
            EvaluationSpec.fit_training(x,training_id="test",split="test")
        spec=EvaluationSpec.fit_training(x,training_id="sha256:train",seed=7,n_projections=12)
        before=spec.to_dict()
        result=evaluate_populations(x,x+2,spec=spec,prediction_sampling="dependent")
        self.assertGreater(result["metrics"]["energy_v"],0)
        self.assertAlmostEqual(result["metrics"]["centered_energy_v_diagnostic"],0,places=12)
        self.assertEqual(spec.to_dict(),before)
        self.assertFalse(result["metadata"]["unbiased_population_estimator"])

    def test_weighted_moments_hand_computation(self):
        mean,cov=weighted_moments([[0.],[2.]],[.25,.75])
        self.assertAlmostEqual(mean[0],1.5)
        self.assertAlmostEqual(cov[0,0],.75)

    def test_invalid_weights(self):
        for weights in ([0.,0.],[-1.,2.],[np.nan,1.]):
            with self.assertRaises(ValueError): energy_distance([[0.],[1.]],[[0.]],weights)
