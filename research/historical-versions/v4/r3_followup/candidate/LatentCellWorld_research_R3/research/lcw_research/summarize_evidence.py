#!/usr/bin/env python3
"""Recompute auditable summaries of the user-supplied R2 CSV, using stdlib only.

This validates aggregates; it does NOT rerun models, inspect hidden raw data,
verify train/test isolation, or upgrade reported mechanisms into causal facts.
Usage: python summarize_evidence.py --csv BASELINE_COMPARISON.csv --output audit.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"stage", "study", "unit", "arm", "rmse_mean", "donor", "seed"}
    if not rows or not required <= rows[0].keys():
        raise ValueError("CSV is empty or misses required column names")
    for i, row in enumerate(rows, start=2):
        for column, value in row.items():
            if value and (column.endswith("_mean") or column.endswith("_sd")):
                if not math.isfinite(float(value)):
                    raise ValueError(f"Nonfinite value at row {i}, column {column}")
    return rows


def unique(rows: list[dict[str, str]], **filters: str) -> dict[str, str]:
    matches = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one summary for {filters}, found {len(matches)}")
    return matches[0]


def donor_means(rows: list[dict[str, str]], stage: str, arm: str,
                metric: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for r in rows:
        if r["stage"] == stage and r["arm"] == arm and r["donor"]:
            key = (r["donor"], r["seed"])
            if key in seen:
                raise ValueError(f"Duplicate donor/seed rows for {stage}/{arm}: {key}")
            seen.add(key)
            grouped[r["donor"]].append(float(r[metric]))
    return {donor: mean(values) for donor, values in sorted(grouped.items())}


def paired(rows: list[dict[str, str]], stage: str, arm: str,
           reference: str, metric: str) -> dict:
    a = donor_means(rows, stage, arm, metric)
    b = donor_means(rows, stage, reference, metric)
    if set(a) != set(b) or not a:
        raise ValueError("Paired arms have unequal or missing donor sets")
    differences = {d: a[d] - b[d] for d in a}
    av, bv = mean(a.values()), mean(b.values())
    return {
        "arm": arm, "reference": reference, "metric": metric,
        "n_donors": len(a), "arm_macro_mean": av, "reference_macro_mean": bv,
        "difference_arm_minus_reference": mean(differences.values()),
        "relative_reduction": (bv - av) / bv if bv else None,
        "wins_lower_is_better": sum(x < 0 for x in differences.values()),
        "losses_lower_is_better": sum(x > 0 for x in differences.values()),
        "ties_exact": sum(x == 0 for x in differences.values()),
        "donor_differences": differences,
        "inference": "descriptive paired differences; no cell/seed pseudoreplication or CI",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_rows(args.csv)
    replay_stage = "R2.4 structured anchor replay"
    metrics = ["energy_mean", "centered_energy_mean", "mmd2_mean",
               "sliced_w1_mean", "rmse_mean", "variance_rmse_mean",
               "negative_fraction_mean"]
    arms = ["anchor", "gaussian", "empirical", "flow",
            "flow_train_mean_source", "rna_mean_shift_empirical"]
    replay = {}
    max_aggregate_error = 0.0
    for arm in arms:
        row = unique(rows, stage=replay_stage, arm=arm, donor="", seed="")
        replay[arm] = {}
        for metric in metrics:
            observed = mean(donor_means(rows, replay_stage, arm, metric).values())
            supplied = float(row[metric])
            max_aggregate_error = max(max_aggregate_error, abs(observed - supplied))
            replay[arm][metric] = observed
    if max_aggregate_error > 1e-10:
        raise ValueError(f"Parse replay aggregate mismatch {max_aggregate_error}")

    oracle = {}
    for arm in ["structured", "latent_mean_shift", "rna_mean_shift",
                "oracle_decode_mean", "oracle_mean_decode"]:
        val = mean(donor_means(rows, "R2.4 sampled means", arm, "rmse_mean").values())
        row = unique(rows, stage="R2.4 sampled means", arm=arm, donor="", seed="")
        if abs(val - float(row["rmse_mean"])) > 1e-10:
            raise ValueError(f"Parse sampled means aggregate mismatch: {arm}")
        oracle[arm] = val

    probes = []
    for study, axis in [("cuomo", "donor"), ("jerber", "donor_only"),
                        ("jerber", "pool_only"), ("jerber", "strict_donor_pool")]:
        by_arm = {}
        for arm in ["RNA_krr", "SE600M_krr", "reactome_biological_anchor_krr",
                    "reactome_random_anchor_krr"]:
            row = unique(rows, stage="R2.3", study=study, axis=axis,
                         arm=arm, stage_pair="all", fold="all", seed="")
            by_arm[arm] = float(row["rmse_mean"])
        probes.append({"study": study, "axis": axis, "rmse": by_arm,
                       "SE_relative_reduction_vs_RNA": 1-by_arm["SE600M_krr"]/by_arm["RNA_krr"],
                       "Reactome_relative_reduction_vs_matched_random":
                       1-by_arm["reactome_biological_anchor_krr"]/by_arm["reactome_random_anchor_krr"]})

    spatial: dict[str, dict[str, float]] = {}
    for stage in ["R2.5 structured", "R2.5 matched graph", "R2.5 simple graph aggregation"]:
        groups: dict[tuple[str, str], list[float]] = defaultdict(list)
        for r in rows:
            if r["stage"] == stage:
                groups[(r["fold"], r["arm"])].append(float(r["rmse_mean"]))
        for (section, arm), values in groups.items():
            spatial.setdefault(section, {})[arm] = mean(values)

    abstract_oracles = {arm: float(unique(rows, stage="R2.1", arm=arm)["rmse_mean"])
                        for arm in ["O1", "O2", "O3", "O4", "O5"]}
    output = {
        "scope": "Recalculation of uploaded CSV and report; model/data execution not verified",
        "inputs": {"csv_name": args.csv.name, "csv_sha256": sha256(args.csv),
                   "report_sha256": sha256(args.report) if args.report else None},
        "csv_row_count": len(rows),
        "stage_counts": dict(sorted(Counter(r["stage"] for r in rows).items())),
        "R23_donor_resolved_rows": sum(r["stage"] == "R2.3" and bool(r["donor"]) for r in rows),
        "parse_replay_donor_seed_arm_rows": sum(r["stage"] == replay_stage and bool(r["donor"]) for r in rows),
        "parse_replay_aggregate_max_abs_error": max_aggregate_error,
        "parse_replay": replay, "parse_sampled_means": oracle,
        "parse_paired_comparisons": [
            paired(rows, replay_stage, "flow", "empirical", "energy_mean"),
            paired(rows, replay_stage, "flow", "empirical", "centered_energy_mean"),
            paired(rows, replay_stage, "flow", "flow_train_mean_source", "energy_mean"),
            paired(rows, replay_stage, "flow", "rna_mean_shift_empirical", "energy_mean")],
        "R23_probes": probes,
        "spatial_seed_means": spatial,
        "abstract_oracle_rmse": abstract_oracles,
        "abstract_O1_O3_absolute_difference": abs(abstract_oracles["O1"]-abstract_oracles["O3"]),
        "unverified": ["Original prediction matrices and cell-level scores",
                       "Raw dataset provenance, preprocessing, and exact split manifests",
                       "Original source, model checkpoints, training logs and SHA manifests",
                       "R2.3 per-donor win counts reported in REPORT(2).md",
                       "Three sampling repeats underlying each Parse donor/seed row",
                       "True intervention mechanism, parameter identifiability, unseen-action transfer"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "rows": len(rows),
                      "parse_aggregate_error": max_aggregate_error}, ensure_ascii=False))


if __name__ == "__main__":
    main()
