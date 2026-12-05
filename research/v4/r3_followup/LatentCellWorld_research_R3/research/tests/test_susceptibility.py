"""Independent numerical contract tests; run the package validate.py entry point."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from scipy import sparse

from lcw_mechanism.world.state import PopulationState, population_moments, FrozenStandardizer
from lcw_mechanism.world.programs import ProgramProjector
from lcw_mechanism.world.identifiability import residual_rank_certificate, estimability_error
from lcw_mechanism.world.spatial import ObservedSpatialGraph, edge_cross_covariance
from lcw_mechanism.world.readout import RidgeReadout, decoder_oracle_ladder
from lcw_mechanism.world.resources import NpyMap, sha256_file
from lcw_mechanism.drug.actions import ActionFeatures, dose_feature
from lcw_research.susceptibility import build_design, SharedSusceptibility, ResponseReference


class SusceptibilityReview(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(52)
        u=rng.normal(size=(12,3,3))
        self.cov=np.einsum('jik,jlk->jil',u,u)+.2*np.eye(3)[None]
        self.q=rng.normal(size=(12,2))
        self.h=rng.normal(size=(3,2))
        self.c=rng.normal(size=(12,2))
        self.cw=rng.normal(size=(12,3,3))
        self.hn=rng.normal(size=(3,2))
        self.units=tuple(f'unit{i}' for i in range(12))

    def test_kronecker_parameter_order_matches_explicit_equations(self):
        b,xs,xn=build_design(self.cov,self.q,self.c,self.cw)
        explicit_s=np.stack([s@self.h@a for s,a in zip(self.cov,self.q)])
        explicit_n=np.stack([s@self.hn@a for s,a in zip(self.cw,self.q)])
        np.testing.assert_allclose((xs@self.h.ravel(order='F')).reshape(12,3),explicit_s,atol=1e-12)
        np.testing.assert_allclose((xn@self.hn.ravel(order='F')).reshape(12,3),explicit_n,atol=1e-12)
        nuisance=np.concatenate([self.q,(self.q[:,:,None]*self.c[:,None,:]).reshape(12,-1)],axis=1)
        g=np.arange(3*nuisance.shape[1],dtype=float).reshape(3,-1)/20
        np.testing.assert_allclose((b@g.ravel(order='F')).reshape(12,3),nuisance@g.T,atol=1e-12)

    def test_exact_null_action_despite_state_context_and_spatial_change(self):
        y=np.stack([s@self.h@a+n@self.hn@a for s,n,a in zip(self.cov,self.cw,self.q)])
        model=SharedSusceptibility(alpha=.001,include_spatial=True,coordinate_id='coord',action_schema_id='actions')
        model.fit(self.cov,self.q,y,contexts=self.c,spatial=self.cw,training_units=self.units)
        pred=model.predict_components(self.cov,np.zeros_like(self.q),contexts=self.c,spatial=self.cw)
        for key in ('delta_mean','action_main_effect','self_effect','neighbor_effect'):
            np.testing.assert_array_equal(pred[key],np.zeros_like(y))

    def test_frozen_operator_and_different_same_mean_populations(self):
        reference=ResponseReference(self.h,None,'coord','actions',('oldunit',))
        y=np.stack([s@self.h@a for s,a in zip(self.cov,self.q)])
        model=SharedSusceptibility(alpha=.001,coordinate_id='coord',action_schema_id='actions')
        model.fit(self.cov,self.q,y,mode='frozen',reference=reference,training_units=self.units)
        before=model.self_operator_.copy()
        # Identical mean, different covariance. No post-treatment inputs are used.
        homogeneous=np.ones((4,3))
        heterogeneous=np.ones((4,3))+np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]])
        m0=population_moments(homogeneous); m1=population_moments(heterogeneous)
        np.testing.assert_array_equal(m0.mean,m1.mean)
        states=np.stack([m0.covariance,m1.covariance])
        actions=np.tile([1.,.5],(2,1))
        out=model.predict_components(states,actions)
        np.testing.assert_array_equal(out['self_effect'][0],np.zeros(3))
        self.assertGreater(np.linalg.norm(out['self_effect'][1]),1e-6)
        np.testing.assert_array_equal(before,model.self_operator_)
        np.testing.assert_array_equal(before,reference.self_operator)

    def test_reference_is_copied_and_readonly(self):
        original=self.h.copy()
        r=ResponseReference(original,None,'coord','actions',('a',))
        original[:]=99
        np.testing.assert_array_equal(r.self_operator,self.h)
        with self.assertRaises(ValueError): r.self_operator[0,0]=9

    def test_constant_covariance_not_independent_mechanism(self):
        cov=np.repeat(np.eye(3)[None],12,axis=0)
        m=SharedSusceptibility(coordinate_id='c',action_schema_id='a')
        m.fit(cov,self.q,self.q@self.h.T,training_units=self.units)
        self.assertEqual(m.rank_certificate_['residual_rank'],0)

    def test_negative_covariance_rejected_at_any_units(self):
        for scale in (1.,1e-10,1e-20):
            bad=-scale*np.eye(3)[None]
            with self.assertRaises(ValueError): build_design(bad,np.ones((1,2)))

    def test_negative_covariance_cannot_hide_behind_other_population_scale(self):
        bad=np.stack([1e10*np.eye(3),-1e-5*np.eye(3)])
        with self.assertRaises(ValueError): build_design(bad,np.ones((2,2)))

    def test_asymmetry_rejected_at_any_units(self):
        base=np.array([[1.,.7],[.1,1.]])
        for scale in (1.,1e-12):
            with self.assertRaises(ValueError): build_design((scale*base)[None],np.ones((1,1)))
