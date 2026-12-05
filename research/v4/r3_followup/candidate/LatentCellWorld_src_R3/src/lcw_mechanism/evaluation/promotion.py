"""Evidence-aware research promotion gates, with no automatic src overwrite.

A passed decision means *the supplied evidence satisfies the declared protocol*.
It is not independent verification of data/experiments or proof of causality.
All effect thresholds and sample-count requirements are supplied by protocol.
Random seeds and sampling repeats never increase the independent-unit count.

No external dependencies; Python >= 3.10. See test_promotion.py for complete
protocol/evidence examples. Keys ending in sha256 are provenance commitments,
not substitutes for reading the corresponding artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

SCHEMA = "lcwm.promotion.v1"
STATUSES = {"passed", "failed", "blocked", "insufficient"}
CLAIMS = {"engineering", "prediction", "mechanism_function", "mechanism_reuse", "unseen_action"}
BASE_CHECKS = {"split_isolation", "train_only_preprocessing", "metric_definition", "output_support"}
ROLES = {
    "engineering": set(),
    "prediction": {"strong_baseline"},
    "unseen_action": {"strong_baseline"},
    "mechanism_function": {"strong_baseline", "necessity_refit", "structure_intervention"},
    "mechanism_reuse": {"strong_baseline", "necessity_refit", "structure_intervention",
                        "frozen_transfer", "initialization_transfer"},
}


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def candidate_digest(directory: str | Path) -> str:
    """Hash regular source/data files, excluding Python caches; reject symlinks."""
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Candidate must be a real directory, not a symlink")
    manifest = []
    for path in sorted(directory.rglob("*")):
        if "__pycache__" in path.relative_to(directory).parts or path.suffix in {".pyc", ".pyo"}:
            continue
        if path.is_symlink():
            raise ValueError(f"Candidate contains a symlink: {path.relative_to(directory)}")
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            manifest.append([path.relative_to(directory).as_posix(), digest.hexdigest()])
        elif not path.is_dir():
            raise ValueError("Candidate contains a nonregular filesystem entry")
    if not manifest:
        raise ValueError("Empty candidate directory")
    return canonical_digest(manifest)


def _summary_status(checks: list[dict]) -> str:
    for status in ("blocked", "failed", "insufficient"):
        if any(check["status"] == status for check in checks):
            return status
    return "passed"


def _paired_summary(rows: list[dict], direction: str) -> dict:
    """Equal repeats -> seeds -> conditions -> units -> independent clusters.

    Biological unit IDs nested within a shared-culture component do not become
    independent replicates. Each cluster key is (dataset_id, cluster_id).
    """
    groups: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    seen: set[tuple] = set()
    axes, contexts, datasets = set(), set(), set()
    cluster_by_unit: dict[tuple[str, str], str] = {}
    for row in rows:
        required = ("dataset_id", "cluster_id", "unit_id", "condition_id",
                    "training_seed", "sampling_repeat", "axis", "split",
                    "candidate_score", "reference_score")
        if any(k not in row or row[k] is None or row[k] == "" for k in required):
            raise ValueError("Paired rows require dataset/cluster/unit/condition/seed/repeat/axis/split/scores")
        if row["split"] != "test":
            raise ValueError("Only frozen test rows may satisfy the gate")
        unit_key = (str(row["dataset_id"]), str(row["unit_id"]))
        cluster = str(row["cluster_id"])
        if unit_key in cluster_by_unit and cluster_by_unit[unit_key] != cluster:
            raise ValueError("The same biological unit is assigned to multiple independence clusters")
        cluster_by_unit[unit_key] = cluster
        key = tuple(str(row[k]) for k in required[:6]) + (str(row["axis"]),)
        if key in seen:
            raise ValueError("Duplicate unit/condition/seed/repeat/axis row")
        seen.add(key)
        a, b = float(row["candidate_score"]), float(row["reference_score"])
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Nonfinite paired score")
        # sampling_repeat is averaged within each training seed.
        leaf = (str(row["dataset_id"]), str(row["cluster_id"]), str(row["unit_id"]),
                str(row["condition_id"]), str(row["axis"]), str(row["training_seed"]))
        groups[leaf].append((a, b))
        axes.add(str(row["axis"]))
        contexts.add((str(row["dataset_id"]), str(row["condition_id"])))
        datasets.add(str(row["dataset_id"]))
    if not groups:
        raise ValueError("No paired rows")

    def collapse(items: dict, remove_index: int) -> dict:
        target: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
        for key, values in items.items():
            value = (mean(v[0] for v in values), mean(v[1] for v in values))
            target[key[:remove_index] + key[remove_index+1:]].append(value)
        return target

    seeds_by_unit_condition: dict[tuple, set[str]] = defaultdict(set)
    for key in groups:
        seeds_by_unit_condition[key[:-1]].add(key[-1])
    # Reduce seed then axis then condition then unit, preserving cluster identity.
    level = collapse(groups, 5)
    level = collapse(level, 4)
    level = collapse(level, 3)
    level = collapse(level, 2)
    cluster_rows = []
    for (dataset, cluster), values in sorted(level.items()):
        a, b = mean(v[0] for v in values), mean(v[1] for v in values)
        signed_gain = b-a if direction == "min" else a-b
        cluster_rows.append({"dataset_id": dataset, "cluster_id": cluster,
                             "candidate": a, "reference": b, "gain": signed_gain})
    candidate = mean(r["candidate"] for r in cluster_rows)
    reference = mean(r["reference"] for r in cluster_rows)
    gain = mean(r["gain"] for r in cluster_rows)
    return {
        "aggregation": "equal repeats, seeds, axes, conditions, units, independent clusters",
        "n_independent_units": len(cluster_rows), "n_datasets": len(datasets),
        "n_contexts": len(contexts), "minimum_training_seeds_per_unit_condition_axis":
            min(len(s) for s in seeds_by_unit_condition.values()),
        "axes": sorted(axes), "candidate_macro": candidate, "reference_macro": reference,
        "absolute_gain": gain,
        "relative_gain": gain / abs(reference) if reference != 0 else None,
        "winning_fraction": sum(r["gain"] > 0 for r in cluster_rows)/len(cluster_rows),
        "unit_differences": cluster_rows,
        "uncertainty": "descriptive only; no automatic p-value or causal conclusion",
    }


def evaluate(protocol: dict, evidence: dict, claim: str | None = None) -> dict:
    """Evaluate one independent claim. Missing evidence never becomes a pass.

    protocol: schema, claim, comparisons, minimum_counts, evaluation_axes,
        required_checks, and optional max_negative_fraction/require_calibration.
    evidence: hashes, level, checks, paired_rows, optional action_design/support.
    comparisons: id, candidate_arm, reference_arm, role, metric, direction,
        min_relative_gain or min_absolute_gain, optional min_winning_fraction.
    threshold zero requires a strictly positive gain (a tie is not evidence).
    """
    if not isinstance(protocol, dict):
        return {"status": "blocked", "claim": claim, "checks": [{"name": "protocol",
                "status": "blocked", "reason": "Protocol must be a dictionary"}]}
    checks: list[dict] = []
    summaries = {}
    claim = claim or protocol.get("claim")

    def add(name: str, status: str, reason: str, **detail: Any) -> None:
        checks.append({"name": name, "status": status, "reason": reason, **detail})

    if protocol.get("schema") != SCHEMA:
        add("schema", "blocked", "Protocol schema is missing or unsupported")
    if claim not in CLAIMS:
        add("claim", "blocked", "Unsupported claim; this gate never certifies causality")
    if protocol.get("claim") != claim:
        add("claim_match", "blocked", "Evaluate each claim with its own preregistered protocol")
    if not isinstance(evidence, dict):
        return {"status": "blocked", "claim": claim, "checks": [{"name": "evidence",
                "status": "blocked", "reason": "Evidence must be a dictionary"}]}

    hashes = evidence.get("hashes", {})
    required_hashes = {"protocol_sha256", "candidate_sha256"}
    if claim != "engineering":
        required_hashes |= {"split_sha256", "train_data_sha256", "preprocess_sha256"}
    for name in sorted(required_hashes):
        value = hashes.get(name)
        if value is None:
            add(name, "insufficient", "Missing provenance hash; do not invent one")
        elif not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            add(name, "blocked", "Malformed SHA-256")
        else:
            add(name, "passed", "Hash supplied; artifact itself is not independently verified")
    try:
        if hashes.get("protocol_sha256") and hashes["protocol_sha256"] != canonical_digest(protocol):
            add("protocol_binding", "blocked", "Evidence is bound to a different protocol")
    except (ValueError, TypeError):
        add("protocol_binding", "blocked", "Protocol is not finite JSON")

    if claim == "engineering":
        required_checks = {"unit_tests", "numerical_invariants"}
    else:
        required_checks = set(BASE_CHECKS)
        if evidence.get("level") != "unit_rows_with_artifact_manifest":
            add("evidence_level", "insufficient", "Scientific promotion requires unit rows and artifact manifest; report summaries alone do not qualify")
        manifest = evidence.get("artifact_manifest")
        if not isinstance(manifest, dict) or not manifest:
            add("artifact_manifest", "insufficient", "Scientific checks need an artifact-to-SHA-256 manifest")
        elif any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v) for v in manifest.values()):
            add("artifact_manifest", "blocked", "Malformed artifact digest")
    required_checks |= set(protocol.get("required_checks", []))
    if claim in {"mechanism_function", "mechanism_reuse"}:
        required_checks |= {"compute_capacity_match", "intervention_semantics"}
    if protocol.get("require_calibration", False):
        required_checks.add("calibration")
    for name in sorted(required_checks):
        check = evidence.get("checks", {}).get(name)
        if not isinstance(check, dict) or not check.get("status"):
            add(name, "insufficient", "Required check has not been supplied")
            continue
        status = check["status"]
        if status not in STATUSES:
            add(name, "blocked", "Unknown evidence-check status")
        elif status == "passed" and not check.get("artifact"):
            add(name, "insufficient", "Passed check needs a traceable artifact reference")
        elif status == "passed" and claim != "engineering" and check.get("artifact") not in evidence.get("artifact_manifest", {}):
            add(name, "insufficient", "Check artifact is absent from the supplied hash manifest")
        else:
            add(name, status, check.get("reason", "Reported evidence check"),
                artifact=check.get("artifact"))

    if claim != "engineering" and claim in CLAIMS:
        comparisons = protocol.get("comparisons", [])
        roles = {c.get("role") for c in comparisons}
        for missing in sorted(ROLES[claim]-roles):
            add("role:"+missing, "insufficient", "Required mechanism/baseline comparison is absent from protocol")
        if not comparisons:
            add("comparisons", "insufficient", "No preregistered paired comparison")
        ids = [c.get("id") for c in comparisons]
        if len(set(ids)) != len(ids) or any(not i for i in ids):
            add("comparison_ids", "blocked", "Comparison IDs must be present and unique")
        requirements = protocol.get("minimum_counts", {})
        if not requirements:
            add("minimum_counts", "insufficient", "Predeclare required independent-unit/dataset/context/seed counts")
        for field in ("n_independent_units", "n_datasets", "n_contexts",
                      "minimum_training_seeds_per_unit_condition_axis"):
            threshold = requirements.get(field)
            if threshold is None:
                add("counts:"+field, "insufficient", "Count threshold is not preregistered")
            elif not isinstance(threshold, int) or isinstance(threshold, bool) or threshold < 1:
                add("counts:"+field, "blocked", "Count threshold must be a positive integer")
        axes = protocol.get("evaluation_axes", [])
        if not axes:
            add("axes", "insufficient", "Declare ID/OOD evaluation axes")
        if claim in {"mechanism_function", "mechanism_reuse"} and not any(a.startswith("ood_") for a in axes):
            add("mechanism_ood", "insufficient", "Mechanism generalization requires an explicitly held-out context axis")
        for comparison in comparisons:
            cid = comparison.get("id", "missing")
            rows = [r for r in evidence.get("paired_rows", []) if r.get("comparison_id") == cid]
            if not rows:
                add("comparison:"+cid, "insufficient", "No paired unit rows")
                continue
            for row in rows:
                if (row.get("candidate_arm") != comparison.get("candidate_arm") or
                    row.get("reference_arm") != comparison.get("reference_arm") or
                    row.get("metric") != comparison.get("metric")):
                    add("comparison_binding:"+cid, "blocked", "Arm or metric differs from preregistered comparison")
                    break
            direction = comparison.get("direction")
            if direction not in {"min", "max"}:
                add("metric_direction:"+cid, "blocked", "Direction must be min or max")
                continue
            try:
                summary = _paired_summary(rows, direction)
                summary["by_axis"] = {axis: _paired_summary([r for r in rows if r["axis"] == axis], direction)
                                      for axis in summary["axes"]}
                summaries[cid] = summary
            except (ValueError, TypeError, KeyError) as error:
                add("paired_rows:"+cid, "blocked", str(error))
                continue
            if set(summary["axes"]) != set(axes):
                add("axes:"+cid, "insufficient", "Observed and preregistered axes differ")
            for field, threshold in requirements.items():
                if field not in summary or not isinstance(threshold, int) or threshold < 1:
                    add("counts:"+cid+":"+field, "blocked", "Unknown or invalid count requirement")
                elif summary[field] < threshold:
                    add("counts:"+cid+":"+field, "insufficient", "Too few declared independent observations",
                        observed=summary[field], required=threshold)
            threshold_keys = [k for k in ("min_relative_gain", "min_absolute_gain") if k in comparison]
            if not threshold_keys:
                add("effect:"+cid, "insufficient", "Practical effect threshold not preregistered")
            for key in threshold_keys:
                threshold = comparison[key]
                value = summary["relative_gain" if key == "min_relative_gain" else "absolute_gain"]
                if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not math.isfinite(threshold) or threshold < 0:
                    add("effect:"+cid+":"+key, "blocked", "Invalid effect threshold")
                elif value is None:
                    add("effect:"+cid+":"+key, "insufficient", "Relative gain undefined for zero reference; preregister absolute gain")
                else:
                    passed = value > 0 if threshold == 0 else value >= threshold
                    add("effect:"+cid+":"+key, "passed" if passed else "failed",
                        "Observed paired effect versus preregistered practical threshold; not a significance test",
                        observed=value, required=threshold)
                    # ID gains must never conceal failure on a held-out axis.
                    for axis, axis_summary in summary["by_axis"].items():
                        axis_gain = axis_summary["relative_gain" if key == "min_relative_gain" else "absolute_gain"]
                        if axis_gain is None:
                            add("axis_effect:"+cid+":"+axis+":"+key, "insufficient", "Axis reference is zero; relative gain undefined")
                        else:
                            axis_pass = axis_gain > 0 if threshold == 0 else axis_gain >= threshold
                            add("axis_effect:"+cid+":"+axis+":"+key, "passed" if axis_pass else "failed",
                                "Every preregistered axis must satisfy the effect threshold", observed=axis_gain, required=threshold)
                    for axis, axis_summary in summary["by_axis"].items():
                        for field, count_threshold in requirements.items():
                            if field in axis_summary and isinstance(count_threshold, int) and count_threshold > 0 and axis_summary[field] < count_threshold:
                                add("axis_counts:"+cid+":"+axis+":"+field, "insufficient",
                                    "Too few independent observations on this axis", observed=axis_summary[field], required=count_threshold)
            if "min_winning_fraction" in comparison:
                threshold = comparison["min_winning_fraction"]
                if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not 0 <= threshold <= 1:
                    add("wins:"+cid, "blocked", "Invalid winning-fraction threshold")
                else:
                    add("wins:"+cid, "passed" if summary["winning_fraction"] >= threshold else "failed",
                        "Independent-cluster direction consistency", observed=summary["winning_fraction"], required=threshold)
                    for axis, axis_summary in summary["by_axis"].items():
                        add("axis_wins:"+cid+":"+axis, "passed" if axis_summary["winning_fraction"] >= threshold else "failed",
                            "Independent-cluster direction consistency on this axis", observed=axis_summary["winning_fraction"], required=threshold)

    if "max_negative_fraction" in protocol:
        observed = evidence.get("support", {}).get("negative_fraction")
        limit = protocol["max_negative_fraction"]
        if observed is None:
            add("support_negative", "insufficient", "Output support statistic absent")
        elif not isinstance(observed, (int, float)) or not 0 <= observed <= 1 or not isinstance(limit, (int, float)) or not 0 <= limit <= 1:
            add("support_negative", "blocked", "Support fractions must be in [0,1]")
        else:
            add("support_negative", "passed" if observed <= limit else "failed",
                "Raw prediction support, before any undeclared projection", observed=observed, required=limit)

    if claim == "unseen_action":
        design = evidence.get("action_design", {})
        train = set(design.get("train_action_ids", []))
        test = set(design.get("test_action_ids", []))
        reference_actions = set(design.get("reference_action_ids", []))
        active_train, active_test = train-reference_actions, test-reference_actions
        if "reference_action_ids" not in design:
            add("action_reference", "insufficient", "Declare reference/control action IDs, including an explicit empty list if none")
        if not train or not test:
            add("action_holdout", "insufficient", "Train/test action identities absent")
        elif active_train & active_test:
            add("action_holdout", "blocked", "Unseen-action claim includes actions observed in training")
        elif len(active_train | active_test) < 2 or design.get("single_active_action", False):
            add("action_holdout", "blocked", "Single-active-action data cannot establish unseen-action generalization")
        elif not active_train or not active_test:
            add("action_holdout", "insufficient", "Active action training and held-out endpoint evidence are both required by this gate")
        elif not design.get("observed_intervention_endpoints", False):
            add("action_holdout", "insufficient", "Observed intervention endpoints have not been documented")
        else:
            add("action_holdout", "passed", "Declared test action identities are disjoint; action/scaffold provenance still needs artifact audit")
        if "ood_action" not in protocol.get("evaluation_axes", []):
            add("action_axis", "insufficient", "unseen_action protocol must include ood_action evaluation")

    try:
        protocol_hash, evidence_hash = canonical_digest(protocol), canonical_digest(evidence)
    except (ValueError, TypeError):
        add("finite_json", "blocked", "Protocol/evidence contains values that cannot be committed as finite JSON")
        protocol_hash, evidence_hash = None, None
    return {"schema": SCHEMA, "claim": claim, "status": _summary_status(checks),
            "checks": checks, "paired_summaries": summaries,
            "protocol_sha256": protocol_hash,
            "evidence_sha256": evidence_hash,
            "independent_experiment_verification": False,
            "meaning": "Supplied evidence versus preregistered criteria; does not prove biological causality or authorize src overwrite"}


def stage_candidate(candidate_directory: str | Path, staging_root: str | Path,
                    protocol: dict, evidence: dict, *, name: str = "candidate",
                    dry_run: bool = True) -> dict:
    """Stage a new copy only after this claim passes. Never edits existing src.

    dry_run is the default. `--copy` in the CLI is explicit execution. Candidate
    digest is recomputed; evidence for some other code cannot stage this code.
    """
    decision = evaluate(protocol, evidence)
    result = {"status": decision["status"], "dry_run": dry_run, "decision": decision,
              "copied": False}
    if decision["status"] != "passed":
        result["reason"] = "Evidence gate did not pass"
        return result
    source = Path(candidate_directory)
    root = Path(staging_root).resolve()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in {"src", ".", ".."}:
        return {**result, "status": "blocked", "reason": "Invalid staging name; src is reserved"}
    if "src" in root.parts:
        return {**result, "status": "blocked", "reason": "Staging under an src directory is forbidden"}
    try:
        digest = candidate_digest(source)
    except (ValueError, OSError) as error:
        return {**result, "status": "blocked", "reason": str(error)}
    if digest != evidence.get("hashes", {}).get("candidate_sha256"):
        return {**result, "status": "blocked", "reason": "Candidate bytes do not match tested artifact digest"}
    destination = root / name
    source = source.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        return {**result, "status": "blocked", "reason": "Source and staging trees overlap"}
    if destination.exists() or destination.is_symlink():
        return {**result, "status": "blocked", "reason": "Destination already exists; overwrites are forbidden"}
    result.update(destination=str(destination), candidate_sha256=digest,
                  reason="Gate passed for this claim; staging is separate from src")
    if not dry_run:
        root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination, symlinks=False,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
        if candidate_digest(destination) != digest:
            result.update(status="blocked", reason="Staged digest mismatch; do not promote this copy")
        else:
            result["copied"] = True
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--staging-root", type=Path)
    parser.add_argument("--name", default="candidate")
    parser.add_argument("--copy", action="store_true", help="Explicitly copy to a new staging directory if passed")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
    if args.candidate or args.staging_root:
        if not args.candidate or not args.staging_root:
            parser.error("--candidate and --staging-root must be given together")
        result = stage_candidate(args.candidate, args.staging_root, protocol, evidence,
                                 name=args.name, dry_run=not args.copy)
    else:
        if args.copy:
            parser.error("--copy requires candidate and staging root")
        result = evaluate(protocol, evidence)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    raise SystemExit(0 if result["status"] == "passed" else 2)


if __name__ == "__main__":
    main()
