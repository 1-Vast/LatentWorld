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


class IdentifiabilityReview(unittest.TestCase):
    def test_background_unit_change_preserves_mechanism_and_nuisance_rank(self):
        time = np.arange(4, dtype=float)
        mechanism = (1 + time)[:, None]
        for scale in (1., 1e-10, 1e10):
            nuisance = np.column_stack((np.ones(4), time * scale, np.zeros(4)))
            result = residual_rank_certificate(mechanism, nuisance)
            self.assertEqual(result['nuisance_rank'], 2)
            self.assertEqual(result['residual_rank'], 0)
    def test_nuisance_cannot_be_falsely_independent_via_roundoff(self):
        rng=np.random.default_rng(130)
        b=rng.normal(size=(32,3))
        for scale in (1e-15,1.,1e15):
            x=scale*(b@rng.normal(size=(3,2)))
            r=residual_rank_certificate(x,b)
            self.assertEqual(r['residual_rank'],0)
            self.assertFalse(r['ridge_restores_identifiability'])

    def test_zero_design_rank_zero(self):
        r=residual_rank_certificate(np.zeros((10,4)),np.ones((10,1)))
        self.assertEqual(r['raw']['rank'],0)
        self.assertEqual(r['residual_rank'],0)
        self.assertFalse(r['full_column_rank_after_nuisance'])

    def test_true_independent_residual_design(self):
        rng=np.random.default_rng(140)
        x=rng.normal(size=(40,4)); b=np.ones((40,1))
        r=residual_rank_certificate(x,b)
        self.assertEqual(r['residual_rank'],4)
        self.assertEqual(r['causal_identification'],'not_established')

    def test_estimability_is_invariant_to_nonzero_query_scale(self):
        train=np.array([[1.,0.]])
        for scale in (1.,1e-9,1e-15,1e-200):
            e=estimability_error(train,[[0.,scale],[scale,0.],[0.,0.]])
            np.testing.assert_allclose(e,[1.,0.,0.],atol=1e-12)

    def test_estimability_on_zero_training_design(self):
        e=estimability_error(np.zeros((3,2)),[[1.,1.],[0.,0.]])
        np.testing.assert_allclose(e,[1.,0.],atol=1e-12)

    def test_estimability_rejects_invalid_rank_thresholds(self):
        for rtol in (0,-.1,1,np.nan):
            with self.assertRaises(ValueError): estimability_error([[1.,0.]],[[0.,1.]],rtol=rtol)

class MasksStatesActionsReview(unittest.TestCase):
    def test_program_hidden_genes_do_not_enter_overlapping_programs(self):
        p=ProgramProjector(('a','b','c'),('p','q'),[[1,1],[1,0],[0,1]],provenance='fixed')
        mask=np.array([False,True,True])
        x=p.transform([[np.nan,2,4]],gene_ids=('a','b','c'),visible=mask)
        y=p.transform([[1e9,2,4]],gene_ids=('a','b','c'),visible=mask)
        np.testing.assert_array_equal(x['values'],y['values'])
        np.testing.assert_array_equal(x['values'],[[2,4]])

    def test_missing_panels_have_different_coordinate_id(self):
        p=ProgramProjector(('a','b'),('p',),[[1],[1]],provenance='fixed')
        x=p.transform([[1.,100.]],gene_ids=('a','b'),measured=np.array([True,False]))
        y=p.transform([[1.,100.]],gene_ids=('a','b'),measured=np.array([False,True]))
        self.assertNotEqual(x['coordinate_id'],y['coordinate_id'])
        s=PopulationState(x['values'],('p',),x['coordinate_id'],'s','u')
        t=PopulationState(y['values'],('p',),y['coordinate_id'],'t','u')
        with self.assertRaises(ValueError): s.assert_compatible(t)

    def test_variable_mask_not_one_mechanism_coordinate_system(self):
        p=ProgramProjector(('a','b'),('p',),[[1],[1]],provenance='fixed')
        result=p.transform([[1.,2.],[3.,4.]],gene_ids=('a','b'),measured=np.array([[True,False],[False,True]]))
        self.assertIsNone(result['coordinate_id'])
        with self.assertRaises(ValueError):
            PopulationState(result['values'],('p',),result['coordinate_id'],'s','u')

    def test_population_and_standardizer_are_frozen_copies(self):
        x=np.array([[1.,2.],[3.,4.]])
        s=PopulationState(x,('a','b'),'c','s','u')
        x[:]=100
        np.testing.assert_array_equal(s.values,[[1,2],[3,4]])
        with self.assertRaises(ValueError): s.values[0,0]=9
        f=FrozenStandardizer(('a','b'),'a'*64)
        with self.assertRaises(ValueError): f.fit(x,split='test')
        f.fit(x,split='train')
        with self.assertRaises(RuntimeError): f.fit(x,split='train')
        with self.assertRaises(ValueError): f.transform(x,('b','a'))

    def test_action_exact_zero_and_unknown_is_not_negative(self):
        a=ActionFeatures(np.array([.2,.7]),('t1','t2'),np.ones(2,dtype=bool),'external','drug')
        np.testing.assert_array_equal(a.contrast(a),[0,0])
        unknown=ActionFeatures(np.array([.2,0.]),('t1','t2'),np.array([True,False]),'external','drug')
        with self.assertRaises(ValueError): unknown.contrast(unknown)

    def test_dose_units_and_vehicle(self):
        a=dose_feature(1,'uM',reference_scale_molar=1e-6)
        b=dose_feature(1000,'nM',reference_scale_molar=1e-6)
        self.assertAlmostEqual(a,b,places=15)
        self.assertEqual(dose_feature(0,'uM',reference_scale_molar=1e-6),0.)

class SpatialReview(unittest.TestCase):
    def test_section_boundaries_and_cell_order(self):
        with self.assertRaises(ValueError):
            ObservedSpatialGraph([[0,1],[1,0]],('a','b'),('s1','s2'),'micron','observed')
        graph=ObservedSpatialGraph.from_coordinates([[0,0],[1,0],[2,0]],('a','b','c'),('s','s','s'),k=1,coordinate_unit='micron',provenance='observed')
        state=PopulationState([[0.,1.],[1.,0.],[2.,1.]],('p','q'),'c','sample','unit')
        with self.assertRaises(ValueError): edge_cross_covariance(state,graph,cell_ids=('b','a','c'))

    def test_section_shift_invariance(self):
        adj=sparse.csr_matrix([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]])
        ids=('a','b','c','d'); sections=('s1','s1','s2','s2')
        graph=ObservedSpatialGraph(adj,ids,sections,'micron','observed')
        x=np.array([[0.,1.],[2.,3.],[1.,2.],[4.,6.]])
        shifted=x+np.array([[100,2],[100,2],[-20,50],[-20,50]])
        s=PopulationState(x,('p','q'),'c','s','u')
        t=PopulationState(shifted,('p','q'),'c','t','u')
        np.testing.assert_allclose(edge_cross_covariance(s,graph,cell_ids=ids),edge_cross_covariance(t,graph,cell_ids=ids),atol=1e-12)

    def test_graph_state_joint_permutation_equivariance(self):
        ids=('a','b','c'); sections=('s','s','s')
        adj=np.array([[0,1,2],[1,0,0],[2,0,0]],float)
        graph=ObservedSpatialGraph(adj,ids,sections,'micron','observed')
        x=np.array([[1.,2.],[4.,1.],[3.,6.]])
        s=PopulationState(x,('p','q'),'c','s','u',weights=[.1,.3,.6])
        perm=np.array([2,0,1]); newids=tuple(ids[i] for i in perm)
        graph2=ObservedSpatialGraph(adj[np.ix_(perm,perm)],newids,sections,'micron','observed')
        t=PopulationState(x[perm],('p','q'),'c','s','u',weights=s.weights[perm])
        np.testing.assert_allclose(edge_cross_covariance(s,graph,cell_ids=ids),edge_cross_covariance(t,graph2,cell_ids=newids),atol=1e-12)

class ReadoutResourcesReview(unittest.TestCase):
    def test_readout_freezes_fit_and_declares_support_policy(self):
        x=np.array([[0.],[1.],[2.]]); y=2*x-1
        r=RidgeReadout(alpha=.01).fit(x,y,split='train')
        with self.assertRaises(RuntimeError): r.fit(x,y,split='train')
        raw=r.predict([[-10.]])
        clipped=r.predict([[-10.]],support_policy='project_nonnegative')
        self.assertLess(raw[0,0],0)
        self.assertEqual(clipped[0,0],0)

    def test_decoder_mean_and_mean_decoder_are_distinct_diagnostics(self):
        y=np.array([[1.],[4.]])
        result=decoder_oracle_ladder(y,lambda t:np.sqrt(t),lambda z:z**2)
        self.assertEqual(result['target_cellwise_decode_mean_rmse'],0.)
        self.assertGreater(result['target_center_decode_rmse'],0)
        self.assertFalse(result['use_for_checkpoint_selection'])
        self.assertEqual(result['latent_center_residual_identity_max_error'],0)

    def test_mmap_releases_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test.npy'; np.save(path,np.arange(8))
            resource=NpyMap(path)
            with resource as values:
                mapping=values._mmap
                np.testing.assert_array_equal(values,np.arange(8))
            self.assertIsNone(resource.array)
            self.assertTrue(mapping.closed)
            self.assertEqual(len(sha256_file(path)),64)
