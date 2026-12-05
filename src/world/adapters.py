"""Manifest-driven H5AD preparation and offline Tahoe row parsing.

No cells are matched across treatment conditions, no spatial coordinates are
inferred, and no target-derived features are constructed. All train/val/test
assignments must be declared before expression-dependent feature selection.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import tempfile
import shutil
from typing import Any, Mapping, Sequence
import numpy as np

from src.world.provenance import validate_manifest, audit_provenance


def dose_to_um(value: float, unit: str) -> float:
    """Convert a nonnegative molar concentration to micromolar without guessing."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError("dose must be a numeric concentration")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("dose must be finite and nonnegative")
    key = str(unit).strip().replace("µ", "u").replace("μ", "u").lower()
    factors = {"m": 1e6, "mm": 1e3, "um": 1., "nm": 1e-3,
               "mol/l": 1e6, "mmol/l": 1e3, "umol/l": 1., "nmol/l": 1e-3}
    if key not in factors:
        raise ValueError(f"unsupported molar dose unit {unit!r}; mass, percent, and missing units need an explicit conversion")
    answer = value * factors[key]
    if not math.isfinite(answer):
        raise ValueError("converted dose overflows")
    return answer


def parse_tahoe_dose(value: Any) -> dict:
    """Parse one Tahoe ``drugname_drugconc`` safely; never use Python eval.

    A combination is rejected because a scalar single-drug action cannot encode
    distinct components/doses faithfully.
    """
    if isinstance(value, str):
        if len(value) > 10000:
            raise ValueError("unexpectedly long drugname_drugconc")
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as exc:
            raise ValueError("invalid drugname_drugconc literal") from exc
    if isinstance(value, (tuple, list)) and len(value) == 3 and isinstance(value[0], str):
        value = [value]
    if not isinstance(value, (tuple, list)) or len(value) != 1:
        raise ValueError("exactly one drug-dose tuple is supported; combinations require a compositional action schema")
    entry = value[0]
    if not isinstance(entry, (tuple, list)) or len(entry) != 3 or not isinstance(entry[0], str) or not entry[0]:
        raise ValueError("expected (drug_name, concentration, unit)")
    drug, concentration, unit = entry
    return {"drug": drug, "dose_um": dose_to_um(concentration, unit),
            "original_value": float(concentration), "original_unit": str(unit)}


def parse_tahoe_row(row: Mapping, token_to_gene: Mapping[int, str], measured_genes: Sequence[str], *,
                    sample_metadata: Mapping | None = None,
                    selected_genes: Sequence[str] | None = None) -> dict:
    """Convert a sparse Tahoe row to a fixed-gene count vector and measured mask.

    ``measured_genes`` is the actual assay gene universe, not the genes with
    nonzero counts in this cell. Absent sparse entries inside that universe are
    measured zeros. Features outside it remain NaN with observed=False.
    The documented first CLS entry is always removed before count validation.
    """
    genes, values = list(row.get("genes", [])), list(row.get("expressions", []))
    if len(genes) != len(values) or len(genes) < 1:
        raise ValueError("Tahoe genes and expressions must be aligned and contain the initial CLS entry")
    panel = list(measured_genes)
    features = list(panel if selected_genes is None else selected_genes)
    if not panel or len(panel) != len(set(panel)) or not features or len(features) != len(set(features)):
        raise ValueError("measured/selected gene universes must be nonempty and unique")
    if any(not isinstance(g, str) or not g for g in panel + features):
        raise ValueError("gene identifiers must be nonempty strings")
    panel_set = set(panel)
    counts = {}
    seen_tokens = set()
    for token, count in zip(genes[1:], values[1:]):
        if isinstance(token, bool) or int(token) != token:
            raise ValueError("Tahoe gene token IDs must be integers")
        token = int(token)
        if token in seen_tokens:
            raise ValueError("duplicate gene token in Tahoe row")
        seen_tokens.add(token)
        if token not in token_to_gene:
            raise ValueError(f"unknown Tahoe gene token: {token}")
        gene = token_to_gene[token]
        if gene not in panel_set:
            raise ValueError(f"expressed gene {gene!r} absent from declared measured panel")
        if gene in counts:
            raise ValueError("multiple tokens map to the same Ensembl gene; reconcile the gene dictionary first")
        count = float(count)
        if not math.isfinite(count) or count < 0 or not count.is_integer():
            raise ValueError("Tahoe non-CLS expression must be a nonnegative finite raw count")
        counts[gene] = count
    observed = np.asarray([g in panel_set for g in features], dtype=bool)
    x = np.asarray([counts.get(g, 0.) if g in panel_set else np.nan for g in features], dtype=np.float32)
    metadata = {k: str(row.get(k, "")) for k in
                ("drug", "sample", "BARCODE_SUB_LIB_ID", "cell_line_id", "plate", "canonical_smiles", "pubchem_cid")}
    for field in ("sample", "BARCODE_SUB_LIB_ID", "cell_line_id", "plate", "drug"):
        if not metadata[field]:
            raise ValueError(f"Tahoe row is missing {field}")
    active = metadata["drug"] != "DMSO_TF"
    dose = None
    if sample_metadata is not None:
        item = sample_metadata.get(metadata["sample"], sample_metadata)
        if not isinstance(item, Mapping):
            raise ValueError("sample_metadata must map sample IDs to metadata records")
        for field in ("sample", "plate", "drug"):
            if field in item and str(item[field]) != metadata[field]:
                raise ValueError(f"Tahoe row/sample metadata disagree on {field}")
        if active:
            if "drugname_drugconc" not in item:
                raise ValueError("active Tahoe sample needs drugname_drugconc")
            dose = parse_tahoe_dose(item["drugname_drugconc"])
            if dose["drug"] != metadata["drug"]:
                raise ValueError("drugname_drugconc and expression row drug disagree")
        metadata["replicate_id"] = str(item.get("replicate_id", metadata["sample"]))
    else:
        metadata["replicate_id"] = metadata["sample"]
    return {"x": x, "observed": observed, "feature_names": np.asarray(features, dtype="U"),
            "expression_unit": "raw_counts", "raw_library_size": float(sum(counts.values())),
            "cls_removed": True, "active": active, "dose": dose,
            "dose_um": (0. if not active else (None if dose is None else dose["dose_um"])),
            "metadata": metadata}


def _literal_selector(obs, selector: Mapping) -> np.ndarray:
    keep = np.ones(len(obs), dtype=bool)
    for column, wanted in selector.items():
        if column not in obs:
            raise ValueError(f"selector column {column!r} not found in H5AD obs")
        choices = wanted if isinstance(wanted, list) else [wanted]
        if any(isinstance(x, (dict, list)) for x in choices):
            raise ValueError("selector values must be JSON literals or a list of literals")
        keep &= obs[column].isin(choices).to_numpy()
    return keep


def _dense(value) -> np.ndarray:
    return np.asarray(value.toarray() if hasattr(value, "toarray") else value)


def _population_seed(pop, spec, *, base_seed, cap, role):
    """Stable observation sampling independent of candidate action and row order.

    Repeated candidates conditioned on the same declared observation population
    must use the same selected cells; otherwise candidate ranking is confounded
    by a different sampled source for every drug.
    """
    selector = {}
    for key, value in pop.get("selector", {}).items():
        selector[key] = (sorted(value, key=lambda item: json.dumps(item, sort_keys=True))
                         if isinstance(value, list) else value)
    identity = {"path": str(Path(spec["path"]).resolve()), "dataset_id": spec["dataset_id"],
                "sample_id": pop["sample_id"], "role": role,
                "selector": selector, "cell_ids": sorted(map(str, pop.get("cell_ids", []))),
                "measured_genes": list(pop.get("measured_genes", spec.get("measured_genes", []))),
                "max_cells": int(pop.get("max_cells", cap)), "seed": int(base_seed)}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _identity(obs, indices, column, explicit, single, label):
    if column:
        if column not in obs:
            raise ValueError(f"{label} column {column!r} not found")
        raw = obs.iloc[indices][column]
        if raw.isna().any():
            raise ValueError(f"missing {label} in selected observations")
        values = set(raw.astype(str))
        if len(values) != 1:
            raise ValueError(f"one population spans multiple {label} values")
        actual = next(iter(values))
        if explicit is not None and actual != str(explicit):
            raise ValueError(f"declared {label} disagrees with H5AD metadata")
        return actual
    actual = explicit if explicit is not None else single
    if single is not None and explicit is not None and str(single) != str(explicit):
        raise ValueError(f"declared {label} disagrees with the input single-sample declaration")
    return None if actual is None else str(actual)


def _read_population(pop, spec, adata, *, role, cap, seed, normalize_to):
    obs = adata.obs
    if not obs.index.is_unique:
        raise ValueError("H5AD obs_names must be unique; preserve original cell identity before preparation")
    if "cell_ids" in pop:
        ids = [str(x) for x in pop["cell_ids"]]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate cell IDs in population manifest")
        indices = obs.index.get_indexer(ids)
        if (indices < 0).any():
            raise ValueError("population cell_ids not found in H5AD")
    else:
        indices = np.flatnonzero(_literal_selector(obs, pop["selector"]))
    if not len(indices):
        raise ValueError("population selector matched no observations")
    sample = _identity(obs, indices, spec.get("sample_id_column"), pop["sample_id"], spec.get("single_sample_id"), "sample_id")
    donor = _identity(obs, indices, spec.get("donor_id_column"), pop.get("donor_id"), spec.get("single_donor_id"), "donor_id")
    section = _identity(obs, indices, spec.get("section_id_column"), pop.get("section_id"), spec.get("single_section_id"), "section_id")
    spatial = bool(spec.get("coordinates"))
    if spatial and (not section or pop.get("complete_spatial_patch") is not True):
        raise ValueError("spatial population requires a real section identity and complete_spatial_patch=true")
    cap = int(pop.get("max_cells", cap))
    if cap < 1:
        raise ValueError("max_cells must be positive")
    before_cap = len(indices)
    if len(indices) > cap:
        if spatial:
            raise ValueError("spatial patch exceeds max_cells; prepare a coherent complete patch instead of random truncation")
        indices = np.sort(np.random.default_rng(seed).choice(indices, cap, replace=False))
    indices = np.sort(indices)
    gene_ids = (adata.var_names.astype(str).to_numpy() if spec["gene_id_column"] == "index"
                else adata.var[spec["gene_id_column"]].astype(str).to_numpy())
    if len(gene_ids) != len(set(gene_ids)) or any(g in {"", "nan", "None"} for g in gene_ids):
        raise ValueError("gene IDs must be unique, nonmissing identifiers")
    measured = list(pop.get("measured_genes", spec.get("measured_genes", gene_ids)))
    if len(measured) != len(set(measured)) or not measured:
        raise ValueError("measured gene panel must be nonempty and unique")
    gene_lookup = {g: i for i, g in enumerate(gene_ids)}
    if set(measured) - gene_lookup.keys():
        raise ValueError("declared measured genes absent from H5AD var; missing columns cannot be verified as measured zeros")
    columns = np.asarray([gene_lookup[g] for g in measured], dtype=np.int64)
    layer = spec.get("layer", "X")
    matrix = adata.X if layer == "X" else adata.layers[layer]
    # Rows are capped first. All genuinely measured RNA columns remain in the
    # denominator, even when the output uses a small train-selected gene subset.
    values = _dense(matrix[indices, :])[:, columns].astype(np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("measured expression must be finite and nonnegative")
    if spec["input_unit"] == "raw_counts":
        if not np.allclose(values, np.rint(values), atol=1e-6, rtol=0):
            raise ValueError("raw_counts contains noninteger values; declare the actual input unit")
        library = values.sum(1)
        if (library <= 0).any():
            raise ValueError("zero-library cells require explicit upstream QC")
        values = np.log1p(values / library[:, None] * normalize_to)
    else:
        norm = spec.get("normalization", {})
        if not isinstance(norm, dict):
            raise ValueError("normalization must be an explicit metadata object")
        input_sum = spec.get("normalization_target_sum", norm.get("target_sum", -1))
        denominator = spec.get("normalization_denominator", norm.get("denominator"))
        if denominator != "all_measured_rna" or float(input_sum) != normalize_to:
            raise ValueError("pre-normalized input requires matching normalization target_sum and all_measured_rna denominator")
    coords = None
    if spatial:
        coords = _dense(adata.obsm[spec["coordinates"]["obsm_key"]])[indices].astype(np.float32)
        if coords.ndim != 2 or coords.shape[1] not in {2, 3} or not np.isfinite(coords).all():
            raise ValueError("spatial coordinates must be finite [cells,2 or 3]")
    paired, paired_mask, paired_names = None, None, None
    if spec.get("paired"):
        paired_spec = spec["paired"]
        paired = _dense(adata.obsm[paired_spec["obsm_key"]])[indices].astype(np.float32)
        paired_names = list(paired_spec["feature_names"])
        if paired.ndim != 2 or paired.shape[1] != len(paired_names) or len(set(paired_names)) != len(paired_names):
            raise ValueError("paired omics feature schema mismatch")
        mask_key = paired_spec.get("mask_obsm_key")
        paired_mask = (_dense(adata.obsm[mask_key])[indices].astype(bool) if mask_key else np.isfinite(paired))
        if paired_mask.shape != paired.shape or not np.isfinite(paired[paired_mask]).all():
            raise ValueError("invalid paired omics mask/values")
    resolved_path = str(Path(spec["path"]).resolve())
    cell_ids = [resolved_path + "::" + str(obs.index[i]) for i in indices]
    return {"values": values.astype(np.float32), "genes": measured, "coords": coords,
            "sample_id": sample, "donor_id": donor, "section_id": section,
            "dataset_id": spec["dataset_id"], "cell_ids": cell_ids,
            "selected_cells_before_cap": before_cap, "paired": paired,
            "paired_mask": paired_mask, "paired_names": paired_names,
            "coordinate_unit": spec.get("coordinates", {}).get("unit")}


def _select_features(populations, rows, selection):
    """Observed-train-source variance; target and held-out expression is unused."""
    sums, squares, count = {}, {}, {}
    for record, row in zip(populations, rows):
        if row.get("split") != "train":
            continue
        p = record["source"]
        s, q = p["values"].sum(0, dtype=np.float64), np.square(p["values"].astype(np.float64)).sum(0)
        for j, gene in enumerate(p["genes"]):
            sums[gene] = sums.get(gene, 0.) + s[j]
            squares[gene] = squares.get(gene, 0.) + q[j]
            count[gene] = count.get(gene, 0) + len(p["values"])
    eligible = [g for g in count if count[g] >= int(selection.get("min_observed_cells", 2))]
    if not eligible:
        raise ValueError("no train-source genes have sufficient measured cells")
    variance = {g: max(0., squares[g] / count[g] - (sums[g] / count[g]) ** 2) for g in eligible}
    n = int(selection["n_genes"])
    return sorted(eligible, key=lambda g: (-variance[g], g))[:n]


def _cloud(populations, role, features):
    n = max(len(p[role]["values"]) for p in populations)
    x = np.full((len(populations), n, len(features)), np.nan, dtype=np.float32)
    valid = np.zeros(x.shape[:2], dtype=bool)
    observed = np.zeros((len(populations), len(features)), dtype=bool)
    for i, record in enumerate(populations):
        p = record[role]
        lookup = {g: j for j, g in enumerate(p["genes"])}
        dst = [j for j, g in enumerate(features) if g in lookup]
        src = [lookup[features[j]] for j in dst]
        if not dst:
            raise ValueError("population has no measured genes in the requested feature schema")
        size = len(p["values"])
        x[i, :size, np.asarray(dst)] = p["values"][:, src].T
        valid[i, :size] = True
        observed[i, dst] = True
    return {role + "_x": x, role + "_valid": valid, role + "_observed": observed}


def _actions(manifest, rows, base):
    data = {}
    has_molar_dose = any("dose" in row for row in rows)
    dose_unit = manifest.get("dose_unit", "uM" if has_molar_dose else None)
    if dose_unit not in {"uM", "relative", "abstract", "ng_per_mL"}:
        raise ValueError("explicit dose_unit is required for recorded intensity")
    if has_molar_dose and dose_unit != "uM":
        raise ValueError("molar dose records normalize to uM and cannot mix with other intensity units")
    if has_molar_dose and any(row.get("active") and "dose" not in row for row in rows) and manifest.get("dose_unit") != "uM":
        raise ValueError("mixed dose/intensity rows require explicit intensity dose_unit=uM")
    if manifest.get("action_file"):
        path = (base / manifest["action_file"]).resolve()
        with np.load(path, allow_pickle=False) as archive:
            selected = np.asarray([int(row["action_row"]) for row in rows])
            for key in archive.files:
                if key.startswith("action_") and key.endswith(("_x", "_mask")):
                    if selected.min() < 0 or selected.max() >= len(archive[key]):
                        raise ValueError("action_row outside action_file")
                    data[key] = archive[key][selected]
                elif key.startswith("action_") and key.endswith("_names"):
                    data[key] = archive[key]
            if "action_version" in archive and str(archive["action_version"].item()) != manifest["action_version"]:
                raise ValueError("action_file version differs from manifest")
    else:
        schema = manifest.get("action_schema",{})
        if not isinstance(schema, dict) or (not schema and not all(row.get("event")=="natural" for row in rows)):
            raise ValueError("action_schema must be a nonempty mapping")
        if any(set(row.get("action", {})) - set(schema) for row in rows):
            raise ValueError("row contains an undeclared action block")
        for name, names in schema.items():
            if not name.isidentifier() or not names or len(names) != len(set(names)):
                raise ValueError("invalid action block name or feature schema")
            x = np.zeros((len(rows), len(names)), dtype=np.float32)
            mask = np.zeros_like(x, dtype=bool)
            for i, row in enumerate(rows):
                item = row.get("action", {}).get(name)
                if item is not None:
                    values = np.asarray(item["values"], dtype=np.float32)
                    masks = np.asarray(item["mask"], dtype=bool)
                    if values.shape != (len(names),) or masks.shape != values.shape:
                        raise ValueError("action feature/mask shape mismatch")
                    x[i], mask[i] = values, masks
            data.update({f"action_{name}_x": x, f"action_{name}_mask": mask,
                         f"action_{name}_names": np.asarray(names, dtype="U")})
    active, intensity = [], []
    for row in rows:
        if type(row.get("active")) is not bool:
            raise ValueError("endpoint/query rows need an explicit boolean active field")
        active.append(row["active"])
        if "dose" in row:
            value = dose_to_um(row["dose"]["value"], row["dose"]["unit"])
        elif "intensity" in row:
            value = float(row["intensity"])
        elif not row["active"]:
            value = 0.
        else:
            raise ValueError("active action requires dose or explicitly recorded intensity")
        if not math.isfinite(value) or value < 0 or (not row["active"] and value != 0):
            raise ValueError("invalid intensity/active combination")
        intensity.append(value)
    data.update(active=np.asarray(active, dtype=bool), intensity=np.asarray(intensity, dtype=np.float32),
                dose_unit=np.asarray(dose_unit),
                action_version=np.asarray(manifest["action_version"], dtype="U"),
                source_kind=np.asarray(manifest["source_kind"], dtype="U"),
                endpoint_label=np.asarray(manifest["endpoint_label"], dtype="U"))
    return data


def _source_times(manifest, rows):
    fields = {key for row in rows for key in ("source_time", "source_time_hours") if key in row}
    if not fields:
        return {}
    if len(fields) != 1:
        raise ValueError("use one source_time convention throughout the manifest")
    field = fields.pop()
    unit = manifest.get("source_time_unit", "hours" if field == "source_time_hours" else None)
    factors = {"hours": 1., "days": 24.}
    if unit not in factors or (field == "source_time_hours" and unit != "hours"):
        raise ValueError("source_time needs an explicit source_time_unit of hours or days")
    values = [row.get(field) for row in rows]
    if any(v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))
                              or not np.isfinite(v) or v < 0) for v in values):
        raise ValueError("source_time must be a nonnegative number or null")
    return {"source_time_hours": np.asarray(values, dtype=np.float64) * factors[unit]}


def prepare_archive(manifest: Mapping | str | Path, output: str | Path) -> dict:
    """Prepare and validate a bounded population archive from explicit H5AD input.

    Return a receipt; output ending in .npz is compressed, otherwise it is a
    directory of .npy arrays suitable for memory mapping. Existing output paths
    are rejected, so a failed conversion cannot replace an existing dataset.
    ``max_cells`` defaults to 256 per population. Spatial selections over that
    limit are rejected rather than randomly thinned.
    """
    try:
        import anndata
    except ImportError as exc:
        raise ImportError("H5AD preparation requires anndata and h5py") from exc
    if isinstance(manifest, (str, Path)):
        manifest_path = Path(manifest).resolve()
        base = manifest_path.parent
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
    else:
        base = Path.cwd()
        manifest = json.loads(json.dumps(manifest))
    declaration_audit = validate_manifest(manifest)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    sidecar = output.with_suffix(".provenance.json") if output.suffix == ".npz" else output / "provenance.json"
    if sidecar.exists():
        raise FileExistsError(f"provenance output already exists: {sidecar}")
    normalize_to = float(manifest.get("normalization_target_sum", 10000.))
    if not math.isfinite(normalize_to) or normalize_to <= 0:
        raise ValueError("normalization_target_sum must be positive and finite")
    rows, inputs = manifest["rows"], manifest["inputs"]
    evaluation_labels = {}
    for field in ("evaluation_plate_id", "evaluation_arm_id"):
        if any(field in row for row in rows):
            if manifest["kind"] != "endpoint":
                raise ValueError(f"{field} is only defined for an endpoint archive")
            values = [row.get(field, "") for row in rows]
            if not all(isinstance(value, str) for value in values):
                raise ValueError(f"{field} must contain text labels")
            evaluation_labels[field] = np.asarray(values, dtype="U")
    if "evaluation_arm_id" in evaluation_labels and "evaluation_plate_id" not in evaluation_labels:
        raise ValueError("evaluation_arm_id needs an explicit evaluation_plate_id")
    source_times = _source_times(manifest,rows) if manifest["kind"] in {"endpoint", "query"} else {}
    opened, populations, provenance = {}, [], []
    try:
        for name, spec in inputs.items():
            path = (base / spec["path"]).resolve()
            spec["path"] = str(path)
            opened[name] = anndata.read_h5ad(path, backed="r")
        for i, row in enumerate(rows):
            record = {}
            prov = {k: row[k] for k in ("split", "group_id", "source_id", "target_id", "condition_id",
                                       "family_id", "background_id", "control_id", "active","trajectory_id","step_index") if k in row}
            for role in ("source", "target") if manifest["kind"] == "endpoint" else ("source",):
                pop = row[role]
                spec = inputs[pop["input"]]
                cap = int(manifest.get("max_cells", 256))
                sampling_seed = _population_seed(pop, spec, base_seed=int(manifest.get("seed", 0)), cap=cap, role=role)
                p = _read_population(pop, spec, opened[pop["input"]], role=role,
                                     cap=cap, seed=sampling_seed,
                                     normalize_to=normalize_to)
                record[role] = p
                if "canonical_donor_id" in pop:
                    prov[f"{role}_canonical_donor_id"]=pop["canonical_donor_id"]
                for field in ("dataset_id", "sample_id", "donor_id", "section_id", "cell_ids"):
                    if p[field] is not None:
                        prov[f"{role}_{field}"] = p[field]
            provenance.append(prov)
            populations.append(record)
    finally:
        for adata in opened.values():
            if getattr(adata, "isbacked", False):
                adata.file.close()
    audit = audit_provenance(provenance, kind=manifest["kind"], protocol=manifest.get("protocol", "group"))
    features = (list(manifest["feature_names"]) if manifest.get("feature_names") else
                _select_features(populations, rows, manifest["feature_selection"]))
    if not features or len(features) != len(set(features)) or any(not isinstance(g, str) or not g for g in features):
        raise ValueError("feature_names must be unique nonempty gene identifiers")
    data = _cloud(populations, "source", features)
    data.update(feature_names=np.asarray(features, dtype="U"), expression_unit=np.asarray("log1p_normalized"),
                observation_unit=np.asarray(manifest["observation_unit"]), species=np.asarray(manifest["species"]),
                normalization_target_sum=np.asarray(normalize_to, dtype=np.float32))
    if manifest["kind"] == "endpoint":
        data.update(_cloud(populations, "target", features))
        for key in ("target_id", "condition_id", "family_id", "background_id"):
            data[key] = np.asarray([r[key] for r in rows], dtype="U")
        data["protocol"] = np.asarray(manifest.get("protocol", "group"))
    if manifest["kind"] != "query":
        for key in ("split", "group_id", "source_id"):
            data[key] = np.asarray([r[key] for r in rows], dtype="U")
        for key in ("source_dataset_id", "target_dataset_id", "source_sample_id", "target_sample_id",
                    "source_donor_id", "target_donor_id", "source_section_id", "target_section_id", "control_id",
                    "source_canonical_donor_id","target_canonical_donor_id"):
            if any(key in p for p in provenance):
                data[key] = np.asarray([p.get(key, "") for p in provenance], dtype="U")
    else:
        data["query_id"] = np.asarray([r.get("query_id", f"query_{i}") for i, r in enumerate(rows)], dtype="U")
        for key, field in (("dataset_id", "source_dataset_id"), ("source_sample_id", "source_sample_id"),
                           ("source_id", "source_id")):
            if any(field in record for record in provenance):
                data[key] = np.asarray([record.get(field, "") for record in provenance], dtype="U")
        for key in ("condition_id", "family_id", "background_id"):
            if any(key in row for row in rows):
                if not all(isinstance(row.get(key), str) and row[key] for row in rows):
                    raise ValueError(f"query {key} must be present and nonempty in every row when supplied")
                data[key] = np.asarray([r[key] for r in rows], dtype="U")
    spatial = [p["source"] for p in populations if p["source"]["coords"] is not None]
    if spatial:
        units = {p["coordinate_unit"] for p in spatial}
        dims = {p["coords"].shape[1] for p in spatial}
        if len(units) != 1 or len(dims) != 1:
            raise ValueError("one archive must use one coordinate unit and dimension; convert explicitly upstream")
        coords = np.full((*data["source_valid"].shape, next(iter(dims))), np.nan, dtype=np.float32)
        cv = np.zeros(data["source_valid"].shape, dtype=bool)
        for i, p in enumerate(populations):
            c = p["source"]["coords"]
            if c is not None:
                coords[i, :len(c)] = c
                cv[i, :len(c)] = True
        data.update(coords=coords, coord_valid=cv, coordinate_unit=np.asarray(next(iter(units))))
    if manifest["kind"] == "endpoint":
        target_spatial = [p["target"] for p in populations if p["target"]["coords"] is not None]
        if target_spatial:
            units = {p["coordinate_unit"] for p in target_spatial}
            dims = {p["coords"].shape[1] for p in target_spatial}
            if len(units) != 1 or len(dims) != 1:
                raise ValueError("target spatial units/dimensions must be consistent")
            unit = next(iter(units))
            if "coordinate_unit" in data and str(data["coordinate_unit"].item()) != unit:
                raise ValueError("source/target coordinate units differ; transform explicitly upstream")
            tc = np.full((*data["target_valid"].shape, next(iter(dims))), np.nan, dtype=np.float32)
            tm = np.zeros(data["target_valid"].shape, dtype=bool)
            for i, record in enumerate(populations):
                c = record["target"]["coords"]
                if c is not None:
                    tc[i, :len(c)] = c
                    tm[i, :len(c)] = True
            data.update(target_coords=tc, target_coord_valid=tm, coordinate_unit=np.asarray(unit))
    paired_views = [p["source"] for p in populations if p["source"]["paired"] is not None]
    if paired_views or manifest.get("paired_names"):
        names = list(manifest["paired_names"]) if manifest.get("paired_names") else paired_views[0]["paired_names"]
        if len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("paired_names must be unique nonempty identifiers")
        if any(p["paired_names"] != names for p in paired_views):
            raise ValueError("paired input schemas differ; harmonize genuinely paired features upstream")
        px = np.zeros((*data["source_valid"].shape, len(names)), dtype=np.float32)
        pm = np.zeros_like(px, dtype=bool)
        for i, p in enumerate(populations):
            paired = p["source"]["paired"]
            if paired is not None:
                px[i, :len(paired)] = paired
                pm[i, :len(paired)] = p["source"]["paired_mask"]
        data.update(paired_x=px, paired_mask=pm, paired_names=np.asarray(names, dtype="U"))
    if "group_aux_names" in manifest or any("group_aux" in row for row in rows):
        names=manifest.get("group_aux_names")
        if manifest["kind"]!="static" or not isinstance(names,list) or not names or not all(isinstance(n,str) and n for n in names):
            raise ValueError("group_aux requires a static manifest and named auxiliary features")
        values=np.zeros((len(rows),len(names)),dtype=np.float32)
        measured=np.zeros_like(values,dtype=bool)
        strata,aux_strata,sources=[],[],[]
        for i,row in enumerate(rows):
            target=row.get("group_aux")
            stratum=row.get("source_stratum","")
            if target is None:
                strata.append(stratum); aux_strata.append(""); sources.append("")
                continue
            if (not isinstance(target,dict) or not all(isinstance(s,str) and s for s in
                    (stratum,target.get("stratum"),target.get("source_id"))) or target["stratum"]!=stratum):
                raise ValueError("group auxiliary target requires matching RNA and auxiliary strata and a measurement source")
            mean=target.get("mean")
            if not isinstance(mean,list) or len(mean)!=len(names):
                raise ValueError("group_aux.mean must match group_aux_names; use null for unmeasured features")
            for j,val in enumerate(mean):
                if val is not None:
                    values[i,j]=val
                    measured[i,j]=True
            strata.append(stratum); aux_strata.append(target["stratum"]); sources.append(target["source_id"])
        data.update(group_aux_x=values,group_aux_mask=measured,group_aux_names=np.asarray(names,dtype="U"),
                    source_stratum=np.asarray(strata,dtype="U"),group_aux_stratum=np.asarray(aux_strata,dtype="U"),
                    group_aux_source_id=np.asarray(sources,dtype="U"))
    if manifest.get("context_names"):
        names = list(manifest["context_names"])
        cx, cm = np.zeros((len(rows), len(names)), dtype=np.float32), np.zeros((len(rows), len(names)), dtype=bool)
        for i, row in enumerate(rows):
            if "context" in row:
                values, mask = np.asarray(row["context"]["values"], dtype=np.float32), np.asarray(row["context"]["mask"], dtype=bool)
                if values.shape != (len(names),) or mask.shape != values.shape:
                    raise ValueError("context feature schema mismatch")
                cx[i], cm[i] = values, mask
        data.update(context_x=cx, context_mask=cm, context_names=np.asarray(names, dtype="U"))
    if manifest["kind"] in {"endpoint", "query"}:
        data.update(_actions(manifest, rows, base))
        data.update(source_times)
        data.update(evaluation_labels)
        from .data import EVENTS
        for key in ("elapsed_hours","event","trajectory_id","step_index"):
            if any(key in row for row in rows):
                if not all(key in row for row in rows):
                    raise ValueError(f"partial {key} schedule")
                data[key]=np.asarray([EVENTS.index(row[key]) if key=="event" else row[key] for row in rows])
    if "donor_identity_source" in manifest:
        data["donor_identity_source"]=np.asarray(manifest["donor_identity_source"])
    if "program_matrix" in manifest and "program_file" in manifest:
        raise ValueError("use program_matrix or program_file, not both")
    if "program_file" in manifest:
        with np.load((base / manifest["program_file"]).resolve(), allow_pickle=False) as program:
            expected = {"program_matrix", "program_names", "program_source", "feature_names"}
            if not expected <= set(program.files):
                raise ValueError("program_file needs matrix, names, source, and exact feature_names")
            if program["feature_names"].tolist() != features:
                raise ValueError("program_file gene order differs from archive feature_names")
            for key in ("program_matrix", "program_names", "program_source"):
                data[key] = program[key]
            data["program_matrix"] = data["program_matrix"].astype(np.float32)
    elif "program_matrix" in manifest:
        declared_genes = manifest.get("program_feature_names", manifest.get("feature_names"))
        if declared_genes != features:
            raise ValueError("inline program matrix requires its exact fixed gene order; do not infer it after feature selection")
        if not manifest.get("program_names") or not manifest.get("program_source"):
            raise ValueError("inline program matrix needs program_names and a frozen program_source")
        data.update(program_matrix=np.asarray(manifest["program_matrix"], dtype=np.float32),
                    program_names=np.asarray(manifest["program_names"], dtype="U"),
                    program_source=np.asarray(manifest["program_source"], dtype="U"))
    if "gene_groups" in manifest:
        groups = np.asarray(manifest["gene_groups"])
        if groups.shape != (len(features),) or groups.dtype.kind not in "iu" or (groups < 0).any():
            raise ValueError("gene_groups must be a nonnegative integer vector in exact feature order")
        data["gene_groups"] = groups.astype(np.int64)
    # Root Archive validates numerical masks, panels, action aliases, and schema.
    from src.world.data import Archive
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".lcwm_prepare_", dir=output.parent))
    try:
        staged = temporary / ("archive.npz" if output.suffix == ".npz" else "archive")
        if output.suffix == ".npz":
            np.savez_compressed(staged, **data)
        else:
            staged.mkdir()
            for key, value in data.items():
                np.save(staged / (key + ".npy"), value, allow_pickle=False)
        checked = Archive(staged, manifest["kind"])
        receipt = {"archive_path": str(output), "kind": manifest["kind"], "rows": len(rows),
                   "features": len(features), "feature_names": features,
                   "feature_schema_sha256": hashlib.sha256("\n".join(features).encode()).hexdigest(),
                   "normalization": {"target_sum": normalize_to, "denominator": "all_measured_rna"},
                   "declaration_audit": declaration_audit, "provenance_audit": audit,
                   "sidecar_path": str(sidecar), "schema": checked.schema(),
                   "data_status": "locally_converted_user_supplied_H5AD; no biological performance validation"}
        del checked
        staged.rename(output)
        sidecar.write_text(json.dumps({"receipt": receipt, "manifest": manifest, "records": provenance},
                                     ensure_ascii=False, indent=2), encoding="utf-8")
        return receipt
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
