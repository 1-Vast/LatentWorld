"""Synthetic contract tests only; none of these fixtures is experimental evidence."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from lcw_mechanism.evaluation.promotion import SCHEMA, canonical_digest, candidate_digest, evaluate, stage_candidate


def fixtures(claim="prediction"):
    roles = ["strong_baseline"]
    if claim in {"mechanism_function", "mechanism_reuse"}:
        roles += ["necessity_refit", "structure_intervention"]
    if claim == "mechanism_reuse":
        roles += ["frozen_transfer", "initialization_transfer"]
    protocol = {
        "schema": SCHEMA, "claim": claim, "evaluation_axes": ["ood_background"],
        "minimum_counts": {"n_independent_units": 2, "n_datasets": 1, "n_contexts": 2,
                           "minimum_training_seeds_per_unit_condition_axis": 2},
        "comparisons": [{"id": role, "role": role, "candidate_arm": "candidate_"+role,
                         "reference_arm": "reference_"+role, "metric": "rmse", "direction": "min",
                         "min_relative_gain": 0.05, "min_winning_fraction": 1.0} for role in roles],
        "max_negative_fraction": 0.0,
    }
    checks = ["split_isolation", "train_only_preprocessing", "metric_definition", "output_support",
              "compute_capacity_match", "intervention_semantics"]
    evidence = {"level": "unit_rows_with_artifact_manifest", "hashes": {},
                "artifact_manifest": {"fixture_only.json": "a"*64},
                "checks": {key: {"status": "passed", "artifact": "fixture_only.json"} for key in checks},
                "support": {"negative_fraction": 0.0}, "paired_rows": []}
    for field in ["protocol_sha256", "candidate_sha256", "split_sha256", "train_data_sha256", "preprocess_sha256"]:
        evidence["hashes"][field] = "a"*64
    for comparison in protocol["comparisons"]:
        for cluster in ["culture_a", "culture_b"]:
            for condition in ["condition_a", "condition_b"]:
                for seed in [7, 17]:
                    evidence["paired_rows"].append({
                        "comparison_id": comparison["id"], "candidate_arm": comparison["candidate_arm"],
                        "reference_arm": comparison["reference_arm"], "metric": "rmse",
                        "dataset_id": "synthetic_fixture", "cluster_id": cluster, "unit_id": cluster+"_donor",
                        "condition_id": condition, "training_seed": seed, "sampling_repeat": 0,
                        "axis": "ood_background", "split": "test", "candidate_score": 0.9,
                        "reference_score": 1.0})
    evidence["hashes"]["protocol_sha256"] = canonical_digest(protocol)
    return protocol, evidence


def rebind(protocol, evidence):
    evidence["hashes"]["protocol_sha256"] = canonical_digest(protocol)


class PromotionTests(unittest.TestCase):
    def test_prediction_passes_preregistered_contract(self):
        p, e = fixtures()
        result = evaluate(p, e)
        self.assertEqual(result["status"], "passed")
        self.assertFalse(result["independent_experiment_verification"])
        self.assertEqual(result["paired_summaries"]["strong_baseline"]["n_independent_units"], 2)

    def test_seed_repeats_are_not_independent_units(self):
        p, e = fixtures()
        e["paired_rows"] = [r for r in e["paired_rows"] if r["cluster_id"] == "culture_a"]
        rows = copy.deepcopy(e["paired_rows"])
        for r in rows:
            r["training_seed"] += 100
        e["paired_rows"].extend(rows)
        result = evaluate(p, e)
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(result["paired_summaries"]["strong_baseline"]["n_independent_units"], 1)

    def test_members_of_same_culture_are_not_independent(self):
        p, e = fixtures()
        for r in e["paired_rows"]:
            r["cluster_id"] = "one_shared_pool"
        result = evaluate(p, e)
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(result["paired_summaries"]["strong_baseline"]["n_independent_units"], 1)

    def test_report_only_cannot_promote_scientific_claim(self):
        p, e = fixtures()
        e["level"] = "report_summary_only"
        self.assertEqual(evaluate(p, e)["status"], "insufficient")

    def test_missing_manifest_is_insufficient(self):
        p, e = fixtures()
        del e["artifact_manifest"]
        self.assertEqual(evaluate(p, e)["status"], "insufficient")

    def test_protocol_tamper_is_blocked(self):
        p, e = fixtures()
        p["comparisons"][0]["min_relative_gain"] = 0.01
        self.assertEqual(evaluate(p, e)["status"], "blocked")

    def test_metric_binding_mismatch_is_blocked(self):
        p, e = fixtures()
        e["paired_rows"][0]["metric"] = "picked_after_test"
        self.assertEqual(evaluate(p, e)["status"], "blocked")

    def test_negative_support_violation_fails(self):
        p, e = fixtures()
        e["support"]["negative_fraction"] = 0.08
        self.assertEqual(evaluate(p, e)["status"], "failed")

    def test_mechanism_cannot_pass_with_mean_rmse_alone(self):
        p, e = fixtures()
        p["claim"] = "mechanism_function"
        rebind(p, e)
        self.assertEqual(evaluate(p, e)["status"], "insufficient")

    def test_mechanism_control_failure_fails(self):
        p, e = fixtures("mechanism_function")
        for r in e["paired_rows"]:
            if r["comparison_id"] == "necessity_refit":
                r["candidate_score"] = 1.1
        self.assertEqual(evaluate(p, e)["status"], "failed")

    def test_reuse_controls_are_required_and_can_be_assessed(self):
        p, e = fixtures("mechanism_reuse")
        self.assertEqual(evaluate(p, e)["status"], "passed")
        p["comparisons"] = [c for c in p["comparisons"] if c["role"] != "frozen_transfer"]
        rebind(p, e)
        self.assertEqual(evaluate(p, e)["status"], "insufficient")

    def test_single_active_action_blocks_unseen_action_claim(self):
        p, e = fixtures("unseen_action")
        p["evaluation_axes"] = ["ood_action"]
        for r in e["paired_rows"]:
            r["axis"] = "ood_action"
        e["action_design"] = {"train_action_ids": ["PBS"], "test_action_ids": ["IFN"],
                              "reference_action_ids": ["PBS"], "observed_intervention_endpoints": True}
        rebind(p, e)
        self.assertEqual(evaluate(p, e)["status"], "blocked")

    def test_reference_action_may_be_shared_without_active_leakage(self):
        p, e = fixtures("unseen_action")
        p["evaluation_axes"] = ["ood_action"]
        for r in e["paired_rows"]:
            r["axis"] = "ood_action"
        e["action_design"] = {"train_action_ids": ["PBS", "action_A"],
                              "test_action_ids": ["PBS", "action_B"],
                              "reference_action_ids": ["PBS"], "observed_intervention_endpoints": True}
        rebind(p, e)
        self.assertEqual(evaluate(p, e)["status"], "passed")
        e["action_design"]["test_action_ids"] = ["PBS", "action_A"]
        self.assertEqual(evaluate(p, e)["status"], "blocked")

    def test_id_gain_does_not_hide_ood_failure(self):
        p, e = fixtures()
        p["evaluation_axes"] = ["id", "ood_background"]
        original = copy.deepcopy(e["paired_rows"])
        for r in e["paired_rows"]:
            r["candidate_score"] = 1.01
        for r in original:
            r["axis"] = "id"
            r["candidate_score"] = 0.1
        e["paired_rows"].extend(original)
        rebind(p, e)
        result = evaluate(p, e)
        self.assertGreater(result["paired_summaries"]["strong_baseline"]["relative_gain"], .05)
        self.assertEqual(result["status"], "failed")

    def test_validation_rows_are_blocked(self):
        p, e = fixtures()
        e["paired_rows"][0]["split"] = "validation"
        self.assertEqual(evaluate(p, e)["status"], "blocked")

    def test_duplicate_rows_are_blocked(self):
        p, e = fixtures()
        e["paired_rows"].append(copy.deepcopy(e["paired_rows"][0]))
        self.assertEqual(evaluate(p, e)["status"], "blocked")

    def test_zero_reference_requires_absolute_threshold(self):
        p, e = fixtures()
        p["comparisons"][0]["direction"] = "max"
        p["comparisons"][0]["metric"] = "skill_score"
        for r in e["paired_rows"]:
            r["metric"] = "skill_score"
            r["candidate_score"], r["reference_score"] = .1, 0.0
        rebind(p, e)
        self.assertEqual(evaluate(p, e)["status"], "insufficient")
        del p["comparisons"][0]["min_relative_gain"]
        p["comparisons"][0]["min_absolute_gain"] = .05
        rebind(p, e)
        self.assertEqual(evaluate(p, e)["status"], "passed")

    def test_causal_claim_not_supported(self):
        p, e = fixtures()
        p["claim"] = "identified_true_causal_mechanism"
        rebind(p, e)
        self.assertEqual(evaluate(p, e)["status"], "blocked")

    def test_calibration_only_required_if_claimed(self):
        p, e = fixtures()
        p["require_calibration"] = True
        rebind(p, e)
        self.assertEqual(evaluate(p, e)["status"], "insufficient")

    def test_stage_is_dry_by_default_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate = root/"research_candidate"
            candidate.mkdir()
            (candidate/"model.py").write_text("VALUE = 1\n")
            p = {"schema": SCHEMA, "claim": "engineering"}
            e = {"hashes": {"protocol_sha256": canonical_digest(p), "candidate_sha256": candidate_digest(candidate)},
                 "checks": {k: {"status": "passed", "artifact": "test_fixture_only"}
                            for k in ["unit_tests", "numerical_invariants"]}}
            result = stage_candidate(candidate, root/"staging", p, e)
            self.assertEqual(result["status"], "passed")
            self.assertFalse((root/"staging").exists())
            result = stage_candidate(candidate, root/"staging", p, e, dry_run=False)
            self.assertTrue(result["copied"])
            self.assertEqual(candidate_digest(root/"staging"/"candidate"), candidate_digest(candidate))
            self.assertEqual(stage_candidate(candidate, root/"staging", p, e, dry_run=False)["status"], "blocked")
            self.assertEqual(stage_candidate(candidate, root/"src"/"staging", p, e)["status"], "blocked")
            (candidate/"model.py").write_text("VALUE = 2\n")
            self.assertEqual(stage_candidate(candidate, root/"new_staging", p, e)["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
