"""Bounded, non-pickle adapter for already-audited unpaired population summaries.

Raw H5AD extraction is deliberately upstream: actual v5 source/data were not
attached to this delivery. This format must be made separately for each outer
fold using a TRAIN-fitted transform; its hashes are recorded, not invented.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from lcw_mechanism.world.state import finite_array
from lcw_mechanism.world.resources import sha256_file
from lcw_mechanism.evaluation.splits import require_clean_split, connected_components


@dataclass
class EndpointArchive:
    arrays: dict
    manifest: dict
    audit: dict

    @classmethod
    def load(cls, npz_path, manifest_path):
        npz_path, manifest_path = Path(npz_path), Path(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != "lcw.unpaired.summary.v1":
            raise ValueError("Expected schema lcw.unpaired.summary.v1")
        if manifest.get("reference_semantics") not in {"contemporaneous_control", "observational_stage"}:
            raise ValueError("Pretreatment requires a separately validated untreated-drift model; not implemented here")
        for field in ("coordinate_id", "action_schema_id", "training_transform_sha256", "program_or_feature_provenance", "feature_mask_sha256"):
            if not manifest.get(field):
                raise ValueError(f"Missing provenance: {field}")
        digest = manifest["training_transform_sha256"]
        if len(digest) != 64:
            raise ValueError("training_transform_sha256 must be an actual 64-character digest")
        int(digest, 16)
        if len(manifest["feature_mask_sha256"]) != 64:
            raise ValueError("A common measured-feature mask SHA-256 is required")
        int(manifest["feature_mask_sha256"], 16)
        if manifest.get("npz_sha256") != sha256_file(npz_path):
            raise ValueError("Archive digest mismatch")
        with np.load(npz_path, allow_pickle=False) as data:
            arrays = {key: np.array(data[key], copy=True) for key in data.files}
        required = ("source_mean", "source_covariance", "target_mean", "action", "reference_action",
                    "source_rna_mean", "target_rna_mean")
        for name in required:
            if name not in arrays:
                raise ValueError(f"Required array absent: {name}")
            arrays[name] = finite_array(arrays[name], ndim=3 if name == "source_covariance" else 2, name=name).copy()
        j, k = arrays["source_mean"].shape
        if arrays["target_mean"].shape != (j,k) or arrays["source_covariance"].shape != (j,k,k):
            raise ValueError("Source and endpoint program coordinates differ")
        if arrays["action"].shape != arrays["reference_action"].shape or len(arrays["action"]) != j:
            raise ValueError("Action/reference descriptors differ")
        if arrays["source_rna_mean"].shape != arrays["target_rna_mean"].shape or len(arrays["source_rna_mean"]) != j:
            raise ValueError("Expression panels must match")
        if (arrays["source_rna_mean"] < 0).any() or (arrays["target_rna_mean"] < 0).any():
            raise ValueError("This RNA evaluation contract is nonnegative log1p normalized expression")
        if len(manifest.get("coordinate_features", [])) != k or len(set(manifest["coordinate_features"])) != k:
            raise ValueError("Unique coordinate feature names required")
        genes = manifest.get("expression_genes", [])
        if len(genes) != arrays["source_rna_mean"].shape[1] or len(set(genes)) != len(genes):
            raise ValueError("Unique common expression-gene panel required")
        records = manifest.get("records", [])
        if len(records) != j or any(not r.get("unit_id") or not r.get("action_id") for r in records):
            raise ValueError("One independent-unit and action identity per population record is required")
        if any(not r.get("source_sample_id") or not r.get("target_sample_id") for r in records):
            raise ValueError("Actual physical source/target sample identities are required")
        fields = manifest.get("indivisible_relations")
        if not fields:
            raise ValueError("Declare all known sample/donor/pool dependencies before splitting")
        if "unit_id" not in fields or ["source_sample_id", "target_sample_id", "control_id"] not in fields:
            raise ValueError("At minimum include unit_id and a shared source/target/control physical namespace")
        audit = require_clean_split(records, relation_fields=fields)
        for component in connected_components(records, relation_fields=fields):
            if len({records[i]["unit_id"] for i in component}) != 1:
                raise ValueError("unit_id must identify the indivisible component; connected donors/pools are not independent units")
        split_set = {r["split"] for r in records}
        if split_set != {"train", "validation", "test"}:
            raise ValueError("This runner requires disjoint train, validation and test populations")
        if "contexts" in arrays and (arrays["contexts"].ndim != 2 or len(arrays["contexts"]) != j):
            raise ValueError("Context dimensions differ")
        if "spatial_cross" in arrays:
            if arrays["spatial_cross"].shape != (j,k,k) or not manifest.get("observed_source_graph_provenance"):
                raise ValueError("Spatial features require a real observed source graph with verified cell order")
            finite_array(arrays["spatial_cross"], ndim=3)
        actions = {s: {r["action_id"] for r in records if r["split"] == s} for s in split_set}
        audit.update({"npz_sha256": sha256_file(npz_path), "manifest_sha256": sha256_file(manifest_path),
                      "n_active_actions_train": len(actions["train"]),
                      "unseen_action_test_ids": sorted(actions["test"]-actions["train"]),
                      "biological_mechanism_validated": False})
        return cls(arrays, manifest, audit)

    def indices(self, split):
        return np.asarray([i for i,r in enumerate(self.manifest["records"]) if r["split"] == split], dtype=int)

    @property
    def contrasts(self):
        return self.arrays["action"] - self.arrays["reference_action"]

    def unit_weights(self, indices):
        units = [self.manifest["records"][i]["unit_id"] for i in indices]
        return np.asarray([1 / units.count(u) for u in units], dtype=float)


def write_archive(npz_path, manifest_path, arrays, manifest):
    """Export only after actual train-only preprocessing/split audit upstream."""
    npz_path, manifest_path = Path(npz_path), Path(manifest_path)
    if npz_path.exists() or manifest_path.exists():
        raise FileExistsError("Choose new output paths; do not overwrite an experiment archive")
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if any(np.asarray(v).dtype.hasobject for v in arrays.values()):
        raise ValueError("Pickle/object arrays are not allowed")
    np.savez_compressed(npz_path, **arrays)
    content = dict(manifest)
    content["npz_sha256"] = sha256_file(npz_path)
    manifest_path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
    return EndpointArchive.load(npz_path, manifest_path)
