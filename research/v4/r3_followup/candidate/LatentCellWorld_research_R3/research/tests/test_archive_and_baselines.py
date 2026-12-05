import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from lcw_research.archive import EndpointArchive
from lcw_research.synthetic import make_smoke_archive
from lcw_research.run_archive import run
from lcw_research.export_adapter import export_unpaired_population_summaries
from lcw_research.baselines import ContrastRidge, ContrastKernelRidge, contrast_features
from lcw_research.susceptibility import ResponseReference, SharedSusceptibility, altered_reference
from lcw_mechanism.evaluation.splits import audit_split


class BaselineContracts(unittest.TestCase):
    def test_weighted_ridge_and_kernel_ignore_split_duplicate_records(self):
        x=np.array([[1.],[2.]]);q=np.array([[.4],[.7]]);y=np.array([[1.],[3.]])
        repeated=[0,0,1];w=[.5,.5];ww=[.25,.25,.5]
        r1=ContrastRidge(1).fit(x,y,sample_weights=w)
        r2=ContrastRidge(1).fit(x[repeated],y[repeated],sample_weights=ww)
        np.testing.assert_allclose(r1.predict(x),r2.predict(x),atol=1e-12)
        k1=ContrastKernelRidge(.1).fit(x,q,y,sample_weights=w)
        k2=ContrastKernelRidge(.1).fit(x[repeated],q[repeated],y[repeated],sample_weights=ww)
        np.testing.assert_allclose(k1.predict(x,q),k2.predict(x,q),atol=1e-12)

    def test_kernel_reference_contrast_is_exact_zero(self):
        rng=np.random.default_rng(11)
        s,q,y=rng.normal(size=(14,3)),rng.normal(size=(14,2)),rng.normal(size=(14,4))
        model=ContrastKernelRidge(.1).fit(s,q,y)
        np.testing.assert_array_equal(model.predict(s,np.zeros_like(q)),np.zeros_like(y))
        with self.assertRaises(ValueError):ContrastKernelRidge(np.nan)

    def test_ridge_zero_reference_and_train_guard(self):
        rng=np.random.default_rng(12);s=rng.normal(size=(10,3));q=rng.normal(size=(10,2))
        f=contrast_features(s,q);y=rng.normal(size=(10,3))
        model=ContrastRidge(.01).fit(f,y)
        np.testing.assert_array_equal(model.predict(contrast_features(s,np.zeros_like(q))),np.zeros_like(y))
        with self.assertRaises(ValueError):ContrastRidge().fit(f,y,split="test")

    def test_control_random_stream_does_not_recreate_truth(self):
        seed=7;h=np.random.default_rng(seed).normal(size=(4,2))
        ref=ResponseReference(h,None,"coords","actions",("u1",))
        control=altered_reference(ref,"random_frozen",seed=seed)
        self.assertFalse(np.allclose(control.self_operator,h))
        self.assertAlmostEqual(np.linalg.norm(control.self_operator),np.linalg.norm(h))

    def test_shared_physical_control_forms_indivisible_component(self):
        r=[{"source":"shared","target":"a","unit":"d1","split":"train"},
           {"source":"shared","target":"b","unit":"d2","split":"test"}]
        result=audit_split(r,relation_fields=[("source","target"),"unit"])
        self.assertEqual(result["status"],"failed")
        self.assertEqual(result["n_components"],1)

    def test_spatial_and_self_alias_rank_is_detected(self):
        rng=np.random.default_rng(13);f=rng.normal(size=(15,2,2));cov=f@f.transpose(0,2,1)+np.eye(2)
        q=rng.normal(size=(15,2));y=rng.normal(size=(15,2))
        model=SharedSusceptibility(include_spatial=True,coordinate_id="c",action_schema_id="a").fit(
            cov,q,y,spatial=2*cov,training_units=[f"u{i}" for i in range(15)])
        self.assertFalse(model.rank_certificate_["full_column_rank_after_nuisance"])
        self.assertEqual(model.rank_certificate_["self_given_direct_and_neighbor"]["residual_rank"],0)
        with self.assertRaises(ValueError):model.self_operator_[0,0]=4


class ArchiveIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.npz,self.man=make_smoke_archive(self.root/"input")
    def tearDown(self):self.tmp.cleanup()

    def test_no_pickle_and_hash_binding(self):
        good=EndpointArchive.load(self.npz,self.man)
        self.assertEqual(len(good.indices("test")),12)
        content=json.loads(self.man.read_text());content["npz_sha256"]="0"*64
        self.man.write_text(json.dumps(content))
        with self.assertRaises(ValueError):EndpointArchive.load(self.npz,self.man)

    def test_unpaired_export_allows_different_cell_counts(self):
        source=json.loads(self.man.read_text());records=source["records"];n=len(records)
        rng=np.random.default_rng(101)
        xs=[rng.uniform(0,2,(3+i%3,8)) for i in range(n)]
        ys=[rng.uniform(0,2,(7+i%2,8)) for i in range(n)]
        action=np.ones((n,2));reference=np.zeros_like(action)
        exported=export_unpaired_population_summaries(xs,ys,encode=lambda x:x[:,:3],actions=action,
            reference_actions=reference,manifest=source,npz_path=self.root/"unequal.npz",manifest_path=self.root/"unequal.json")
        np.testing.assert_allclose(exported.arrays["source_mean"][0],xs[0][:,:3].mean(0))
        np.testing.assert_allclose(exported.arrays["target_mean"][0],ys[0][:,:3].mean(0))

    def test_physical_sample_leak_is_blocked(self):
        content=json.loads(self.man.read_text())
        content["records"][-1]["source_sample_id"]=content["records"][0]["source_sample_id"]
        self.man.write_text(json.dumps(content))
        with self.assertRaises(ValueError):EndpointArchive.load(self.npz,self.man)

    def test_connected_donors_cannot_be_counted_as_independent_units(self):
        content=json.loads(self.man.read_text())
        content["records"][0]["pool_id"]="shared_pool"
        content["records"][1]["pool_id"]="shared_pool"
        content["indivisible_relations"].append("pool_id")
        self.man.write_text(json.dumps(content))
        with self.assertRaises(ValueError):EndpointArchive.load(self.npz,self.man)

    def test_test_targets_do_not_change_predictions_or_selection(self):
        original=EndpointArchive.load(self.npz,self.man)
        first=run(original,self.root/"run1",alphas=(.01,))
        test=original.indices("test")
        changed=EndpointArchive({k:np.array(v,copy=True) for k,v in original.arrays.items()},original.manifest,original.audit)
        changed.arrays["target_mean"][test]+=20
        changed.arrays["target_rna_mean"][test]+=30
        second=run(changed,self.root/"run2",alphas=(.01,))
        self.assertEqual(first["selection"],second["selection"])
        with np.load(self.root/"run1/predictions.npz") as p1,np.load(self.root/"run2/predictions.npz") as p2:
            for key in p1.files:
                if not key.startswith("oracle_"):
                    np.testing.assert_array_equal(p1[key],p2[key])
        self.assertNotEqual(first["summary_mean_rmse"]["full_source_covariance"],second["summary_mean_rmse"]["full_source_covariance"])
        with self.assertRaises(FileExistsError):run(original,self.root/"run1")

if __name__=="__main__":unittest.main()
