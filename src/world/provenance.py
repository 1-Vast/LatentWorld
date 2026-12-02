"""Strict sample provenance checks, independent of model tensors.

Sample/donor/section identifiers describe physical observations. Renaming a
population or splitting its cells must not manufacture independent experiments.
The checks cannot authenticate an upstream declaration: use a manifest containing
the original experimental metadata, not inferred identities.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping
import numpy as np

ROLES = {"train", "val", "test"}
PROTOCOLS = {"group", "cold_condition", "cold_family", "cold_context", "joint"}


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: expected a nonempty identifier")
    return value


def _register(registry, identity, split, group, label):
    if identity in registry:
        old_split, old_group = registry[identity]
        if old_split != split:
            raise ValueError(f"{label} crosses splits: {identity!r}")
        if old_group != group:
            raise ValueError(f"{label} reused under different group_id: {identity!r}")
    registry[identity] = (split, group)


def audit_provenance(records: Iterable[Mapping[str, Any]], *, kind: str,
                     protocol: str = "group") -> dict:
    """Audit normalized records produced by :func:`prepare_archive`.

    Cell identities must be globally qualified by their actual input observation,
    e.g. resolved H5AD path + obs index. They are never passed to the model.
    A source may recur within a split and group. A target cell can recur as a
    source only when every occurrence identifies the same measured trajectory boundary.
    """
    records = list(records)
    if kind not in {"static", "endpoint", "query"}:
        raise ValueError("kind must be static, endpoint, or query")
    if not records:
        raise ValueError("no population records")
    if kind != "query" and {r.get("split") for r in records} != ROLES:
        raise ValueError("all train/val/test splits are required")
    if protocol not in PROTOCOLS:
        raise ValueError("unknown protocol")

    biological, populations, samples, cells = {}, {}, {}, {}
    sections, donors, control_registry = {}, {}, {}
    source_cells, target_cells = set(), set()
    # A measured intermediate population may be both ends of adjacent edges.
    cell_boundaries = {}
    canonical_donors = {}
    roles = ("source", "target") if kind == "endpoint" else ("source",)
    donor_aliases = {}
    for r in records:
        for role in roles:
            local = r.get(f"{role}_donor_id")
            canonical = r.get(f"{role}_canonical_donor_id")
            if local and canonical:
                alias = (r.get(f"{role}_dataset_id"), local)
                if donor_aliases.setdefault(alias, canonical) != canonical:
                    raise ValueError("local donor_id maps to different canonical donors")
    cold = defaultdict(dict)
    reused_sources = 0
    source_seen = set()
    for r in records:
        trajectory = None
        if "trajectory_id" in r or "step_index" in r:
            trajectory = _identifier(r.get("trajectory_id"), "trajectory_id")
            if type(r.get("step_index")) is not int or r["step_index"] < 0:
                raise ValueError("step_index must be a nonnegative integer")
        split = "query" if kind == "query" else _identifier(r.get("split"), "split")
        group = r.get("group_id", "query")
        if kind != "query":
            group = _identifier(group, "group_id")
            _register(biological, group, split, group, "biological group")
        for role in roles:
            dataset = _identifier(r.get(f"{role}_dataset_id"), f"{role}_dataset_id")
            sample = _identifier(r.get(f"{role}_sample_id"), f"{role}_sample_id")
            _register(samples, (dataset, sample), split, group, "physical sample/control")
            population = r.get(f"{role}_id")
            if population:
                _register(populations, population, split, group, "population identity")
            for field, registry in (("donor_id", donors), ("section_id", sections)):
                value = r.get(f"{role}_{field}")
                if value:
                    alias = (dataset, value)
                    owner = donor_aliases.get(alias, group) if field == "donor_id" else group
                    _register(registry, alias, split, owner, field)
            canonical=r.get(f"{role}_canonical_donor_id")
            if canonical and canonical_donors.setdefault(canonical, split) != split:
                raise ValueError(f"canonical donor_id crosses splits: {canonical!r}")
            cell_ids = list(r.get(f"{role}_cell_ids", []))
            if len(cell_ids) != len(set(cell_ids)):
                raise ValueError(f"duplicate cell identity within {role} population")
            boundary = ((trajectory, r["step_index"] + int(role == "target"), dataset, sample, population)
                        if trajectory is not None else None)
            for cell in cell_ids:
                _register(cells, cell, split, group, "cell identity")
                if kind == "endpoint" and cell_boundaries.setdefault(cell, boundary) != boundary:
                    cell_boundaries[cell] = None
            if role == "source":
                source_cells.update(cell_ids)
                key = (dataset, sample, population)
                reused_sources += int(key in source_seen)
                source_seen.add(key)
            else:
                target_cells.update(cell_ids)
        control = r.get("control_id")
        if control:
            dataset = r.get("control_dataset_id", r["source_dataset_id"])
            _register(control_registry, (dataset, control), split, group, "control identity")
            _register(samples, (dataset, control), split, group, "physical sample/control")
        if kind == "endpoint":
            required = {"condition_id": {"cold_condition", "cold_family", "joint"},
                        "family_id": {"cold_family", "joint"},
                        "background_id": {"cold_context", "joint"}}
            for field, protocols in required.items():
                value = _identifier(r.get(field), field)
                # Vehicle is a shared semantic condition, but its physical
                # control observations must still be disjoint above.
                enforce = field == "background_id" or bool(r.get("active", True))
                if protocol in protocols and enforce:
                    # A condition/family can occur in many biological groups.
                    previous = cold[field].get(value)
                    if previous is not None and previous != split:
                        raise ValueError(f"{field} crosses splits: {value!r}")
                    cold[field][value] = split
    if any(cell_boundaries[cell] is None for cell in source_cells & target_cells):
        raise ValueError("source and target contain the same observed cells; no true longitudinal pairing")
    return {"status": "passed", "kind": kind, "protocol": protocol,
            "rows": len(records), "physical_samples": len(samples),
            "donors": len(donors), "sections": len(sections),
            "unique_observed_cells": len(cells), "reused_source_rows": reused_sources,
            "control_policy": "strict_disjoint_physical_samples"}


def validate_manifest(manifest: Mapping[str, Any]) -> dict:
    """Validate declarations before expression reads or train-only gene selection."""
    if not isinstance(manifest, Mapping):
        raise ValueError("manifest must be a JSON object")
    kind = manifest.get("kind")
    if kind not in {"static", "endpoint", "query"}:
        raise ValueError("kind must be static, endpoint, or query")
    _identifier(manifest.get("species"), "species")
    if manifest.get("observation_unit") not in {"cell", "spot"}:
        raise ValueError("observation_unit must be cell or spot")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("inputs must be a nonempty mapping")
    for key, spec in inputs.items():
        _identifier(key, "input key")
        for field in ("path", "dataset_id", "gene_id_column"):
            _identifier(spec.get(field), f"inputs.{key}.{field}")
        if spec.get("input_unit") not in {"raw_counts", "log1p_normalized"}:
            raise ValueError("each input needs raw_counts or log1p_normalized input_unit")
        if not (spec.get("sample_id_column") or spec.get("single_sample_id")):
            raise ValueError("each input needs sample_id_column or single_sample_id")
        if not spec.get("rna_only", False):
            raise ValueError("rna_only=true must affirm the matrix contains RNA features only")
        if spec["input_unit"] == "raw_counts" and not spec.get("full_measured_rna", False):
            raise ValueError("raw_counts requires full_measured_rna=true for unbiased library normalization")
        if not (spec.get("all_var_genes_measured", False) or spec.get("measured_genes")):
            raise ValueError("declare all_var_genes_measured or measured_genes explicitly")
        coords = spec.get("coordinates")
        if coords:
            _identifier(coords.get("obsm_key"), "coordinates.obsm_key")
            if coords.get("unit") not in {"micrometer", "pixel", "array_index"}:
                raise ValueError("real spatial inputs require known coordinate unit")
            if not (spec.get("section_id_column") or spec.get("single_section_id")):
                raise ValueError("spatial inputs require original section identity")
        paired = spec.get("paired")
        if paired and (paired.get("same_cell") is not True or not paired.get("feature_names")):
            raise ValueError("paired omics requires same_cell=true and fixed feature_names")
    if bool(manifest.get("feature_names")) == bool(manifest.get("feature_selection")):
        raise ValueError("provide exactly one of feature_names and feature_selection")
    if manifest.get("feature_selection"):
        sel = manifest["feature_selection"]
        if kind == "query" or sel.get("method") != "train_variance" or int(sel.get("n_genes", 0)) < 1:
            raise ValueError("only train_variance feature selection on non-query data is supported")
    if manifest.get("context_names") and manifest.get("context_available_before_endpoint") is not True:
        raise ValueError("context must be declared available before the endpoint")
    rows = manifest.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a nonempty population list")
    records = []
    for i, row in enumerate(rows):
        record = {k: row[k] for k in ("split", "group_id", "source_id", "target_id", "condition_id",
                                      "family_id", "background_id", "control_id", "active","trajectory_id","step_index") if k in row}
        if kind != "query":
            for field in ("split", "group_id", "source_id"):
                _identifier(row.get(field), f"rows[{i}].{field}")
        if kind == "static" and any(k in row for k in ("target", "action", "action_row", "dose", "intensity", "active")):
            raise ValueError("static rows cannot contain endpoint or action fields")
        if kind == "query" and any(k in row for k in ("target", "target_id", "split", "group_id")):
            raise ValueError("query rows must not include target or split metadata")
        if kind == "endpoint":
            _identifier(row.get("target_id"), "target_id")
        if kind in {"endpoint", "query"}:
            if type(row.get("active")) is not bool:
                raise ValueError("endpoint/query rows require an explicit boolean active")
            if not row["active"] and float(row.get("intensity", 0.)) != 0.:
                raise ValueError("inactive vehicle intensity must be zero")
        for role in ("source", "target") if kind == "endpoint" else ("source",):
            pop = row.get(role)
            if not isinstance(pop, dict) or pop.get("input") not in inputs:
                raise ValueError(f"rows[{i}].{role}: unknown input")
            spec = inputs[pop["input"]]
            sample = _identifier(pop.get("sample_id"), f"rows[{i}].{role}.sample_id")
            record[f"{role}_dataset_id"] = spec["dataset_id"]
            record[f"{role}_sample_id"] = sample
            for field in ("donor_id", "section_id"):
                val = pop.get(field) or spec.get(f"single_{field}")
                if val:
                    record[f"{role}_{field}"] = _identifier(val, field)
            if "canonical_donor_id" in pop:
                _identifier(manifest.get("donor_identity_source"),"donor_identity_source")
                record[f"{role}_canonical_donor_id"]=_identifier(pop["canonical_donor_id"],"canonical_donor_id")
            if spec.get("coordinates"):
                if pop.get("complete_spatial_patch") is not True:
                    raise ValueError("spatial population must declare a complete_spatial_patch; random truncation is forbidden")
                if not record.get(f"{role}_section_id"):
                    raise ValueError("spatial population needs section_id")
            if "selector" not in pop and "cell_ids" not in pop:
                raise ValueError("each population needs an explicit selector ({} means the whole declared sample) or cell_ids")
            if "selector" in pop and not isinstance(pop["selector"], dict):
                raise ValueError("selector must be a mapping of obs column to literal values")
            if "selector" in pop and "cell_ids" in pop:
                raise ValueError("use selector or cell_ids, not both")
        records.append(record)
    if kind in {"endpoint", "query"}:
        for field in ("endpoint_label", "action_version"):
            _identifier(manifest.get(field), field)
        if manifest.get("source_kind") not in {"pretreatment", "contemporaneous_control"}:
            raise ValueError("source_kind must distinguish pretreatment from contemporaneous_control")
        if not (manifest.get("action_schema") or manifest.get("action_file") or all(r.get("event")=="natural" and not r["active"] for r in rows)):
            raise ValueError("endpoint/query requires action_schema or action_file")
    return audit_provenance(records, kind=kind, protocol=manifest.get("protocol", "group"))


def audit_archive_provenance(data: Mapping[str, np.ndarray]) -> dict:
    """Optional Archive hook for known provenance arrays; legacy data is marked.

    This function checks supplied metadata, not an external sidecar. Missing
    physical sample metadata means no physical-independence claim can be made.
    """
    if "split" not in data:
        return {"status": "query_no_training_split"}
    canonical = [k for k in ("source_canonical_donor_id","target_canonical_donor_id") if k in data]
    if canonical:
        ref=np.asarray(data.get("donor_identity_source",""))
        if ref.shape!=() or ref.dtype.kind!="U" or not str(ref).strip():
            raise ValueError("canonical donors require a documented donor_identity_source")
        seen={}
        for k in canonical:
            ids=np.asarray(data[k])
            if ids.shape!=data["split"].shape or ids.dtype.kind!="U":
                raise ValueError("canonical donor vector does not match rows")
            for donor,split in zip(ids,data["split"]):
                if donor and seen.setdefault(donor,split)!=split:
                    raise ValueError("canonical donor_id crosses splits")
    if "source_sample_id" not in data:
        return {"status": "legacy_unverified_physical_identity"}
    n = len(data["split"])
    records = []
    kind = "endpoint" if "target_x" in data else "static"
    for i in range(n):
        r = {"split": str(data["split"][i]), "group_id": str(data["group_id"][i]),
             "source_id": str(data["source_id"][i])}
        for role in ("source", "target") if kind == "endpoint" else ("source",):
            for field in ("dataset_id", "sample_id", "donor_id", "section_id", "canonical_donor_id"):
                key = f"{role}_{field}"
                if key in data:
                    a = np.asarray(data[key])
                    if a.shape != (n,) or a.dtype.kind != "U":
                        raise ValueError(f"{key}: expected a Unicode vector of length {n}")
                    if str(a[i]):
                        r[key] = str(a[i])
            if f"{role}_dataset_id" not in r:
                r[f"{role}_dataset_id"] = str(data.get("study_id", np.array(["unspecified"] * n))[i])
        for key in ("target_id", "condition_id", "family_id", "background_id", "control_id"):
            if key in data:
                r[key] = str(data[key][i])
        if "active" in data:
            r["active"] = bool(data["active"][i])
        records.append(r)
    protocol = str(np.asarray(data.get("protocol", "group")).item())
    return audit_provenance(records, kind=kind, protocol=protocol)
