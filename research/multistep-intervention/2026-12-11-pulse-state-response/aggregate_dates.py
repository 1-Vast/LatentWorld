"""Aggregate archived pulse scores with equal weight per acquired date within each study."""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import fmean


IRREGULAR = {"min10_optmean_rep1": "2020-01-31", "min10_optmean_rep2": "2021-04-06",
             "min20_optmean_rep1": "2019-11-14", "min20_optmean_rep2": "2019-11-09"}
BEAS = ("2024-10-22", "2024-11-27", "2024-12-23", "2025-02-04")
MEMORY = ("blind", "own", "field", "swap", "direct")
TRANSFER = ("carry", "additive", "state_jump", "interval", "fir")
MEMORY_STRATA = ("paired/all", "roll48/two_or_more")


def well_scores(transfer, memory, shape):
    strata = {}
    for name in MEMORY_STRATA:
        row = memory.get(name, {})
        s = row.get("scores", {})
        if s and set(s) != set(MEMORY):
            raise ValueError(f"Incomplete {name} method set")
        denominator = s["blind"]["centered_null_mse"] if s else None
        values = {"centered_null_mse": denominator}
        for method in MEMORY:
            err = s[method]["centered_mse"] if s else None
            r2 = s[method]["centered_r2"] if s else None
            if s:
                if s[method]["centered_null_mse"] != denominator or (
                        (r2 is None) != (denominator == 0)):
                    raise ValueError(f"Inconsistent null error for {name}/{method}")
                if r2 is not None and not isclose(r2, 1-err/denominator, abs_tol=1e-10):
                    raise ValueError(f"Inconsistent R² for {name}/{method}")
            values["centered_r2."+method] = r2
            values["centered_mse."+method] = err
        counts = {k: row.get(k, 0) for k in ("windows", "cell_windows")}
        if name == "paired/all":
            counts["proposed_pairs"] = memory["coverage"]["proposed_pairs"]
        else:
            counts["complete_48min_windows_all_pulse_counts"] = memory["coverage"]["complete_open48_windows"]
        strata[name] = dict(values=values, coverage=counts, scored=bool(counts["windows"]))

    row = transfer["open"].get("local_matched_fixed", {})
    values = {m: row["scores"][m]["120"]["curve_rmse"] if row else None for m in TRANSFER}
    counts = {k: row.get(k, 0) for k in ("windows", "cell_windows", "distinct_tracks")}
    strata["local_matched_fixed/120/curve_rmse"] = dict(values=values, coverage=counts, scored=bool(row))
    branch = transfer["branch"]
    row = branch["evaluated"].get("fixed", {})
    counts = dict(proposed_pairs=len(branch["proposed_pairs"]), cross_target_excluded=branch["cross_target_excluded"],
                  pairs=row.get("pairs", 0), cell_pairs=row.get("cell_pairs", 0))
    values = {"pair_curve_rmse."+m: row["scores"][m]["pair_curve_rmse"] if row else None for m in TRANSFER}
    for t in (2, 6):
        values[f"observed_plus{t}"] = row["observed_curve"][t] if row else None
    strata["fixed/branch"] = dict(values=values, coverage=counts, scored=bool(row))

    n = shape["pairs"] if shape else 0
    if n > counts["pairs"] or (shape and n + shape["missing_or_small"] != counts["pairs"]):
        raise ValueError("Shape and matched transfer pairs disagree")
    counts = dict(splittable_pairs=n, fixed_pairs_below_four_tracks=counts["pairs"]-n)
    values = {k: shape[k] if shape else None for k in ("cross_half_inner_product", "cross_half_in_source_shape",
                                                       "cross_half_outside_source_shape")}
    for m in ("source_oracle", "empirical_half"):
        values["rmse."+m] = shape["rmse"][m] if shape else None
    strata["shape/plus1_to_9"] = dict(values=values, coverage=counts, scored=bool(n))
    return strata


def summarize(records):
    rows = list(records.values())
    means = {}
    for key in rows[0]["values"]:
        values = [r["values"][key] for r in rows if r["values"][key] is not None]
        means[key] = fmean(values) if values else None
    totals = {k: sum(r["coverage"][k] for r in rows) for k in rows[0]["coverage"]}
    return dict(values=means, coverage=totals)


def date_report(wells):
    dates = {}
    for date, group in sorted(wells.items()):
        fields = {}
        for label in next(iter(group.values())):
            rows = {well: data[label] for well, data in group.items()}
            summary = summarize(rows)
            summary["scored_wells"] = [w for w, r in rows.items() if r["scored"]]
            if label in MEMORY_STRATA:
                summary["r2_defined_wells"] = [w for w, r in rows.items() if r["values"]["centered_r2.blind"] is not None]
                summary["null_mse_by_well"] = {w: r["values"]["centered_null_mse"] for w, r in rows.items()}
            fields[label] = summary
        dates[date] = dict(wells=list(group), strata=fields)
    macro = {}
    for label in next(iter(dates.values()))["strata"]:
        rows = {d: row["strata"][label] for d, row in dates.items()}
        summary = summarize(rows)
        used = [d for d, r in rows.items() if r["scored_wells"]]
        summary.update(scored_dates=used, scored_date_count=len(used),
                       scored_well_count=sum(len(r["scored_wells"]) for r in rows.values()))
        if label in MEMORY_STRATA:
            defined = [d for d, r in rows.items() if r["r2_defined_wells"]]
            summary.update(r2_defined_dates=defined, r2_defined_date_count=len(defined),
                           r2_defined_well_count=sum(len(r["r2_defined_wells"]) for r in rows.values()))
        macro[label] = summary
    return dict(registered_date_count=len(dates), dates=dates, date_macro=macro)


def aggregate(root):
    cohorts = {"MCF10A_irregular": {}, "BEAS_2B": {}}
    files = {}
    weights = set()
    for group in ("irregular", "beas1", "beas2"):
        archives = []
        for experiment in ("transfer", "memory", "shape"):
            key = f"{experiment}_{group}/summary.json"
            raw = (root/key).read_bytes()
            files[key] = hashlib.sha256(raw).hexdigest()
            archives.append(json.loads(raw))
        transfer, memory, shape = archives
        weights.update((transfer["weights_sha"], memory["weights_sha"]))
        mapping = IRREGULAR if group == "irregular" else {d: d for d in BEAS}
        if (set(transfer["fields"]) != set(mapping) or set(memory["external_sha"]) != set(mapping)
                or not set(shape["fields"]).issubset(mapping)):
            raise ValueError(f"Unexpected experimental field list for {group}")
        cohort = cohorts["MCF10A_irregular" if group == "irregular" else "BEAS_2B"]
        for field, date in mapping.items():
            t = transfer["fields"][field]
            if memory["external_sha"][field] != t["input_sha"]:
                raise ValueError(f"Transfer and memory have different sources for {group}/{field}")
            strata = well_scores(t, memory["test"][field], shape["fields"].get(field))
            cohort.setdefault(date, {})[f"{group}/{field}"] = strata
    if len(weights) != 1:
        raise ValueError("Summaries do not use the same frozen source weights")
    return dict(units="Original log(nuclear/whole-image intensity) per study. RMSE and signed curves use this scale; MSE and cross-half inner products use squared units. R² is dimensionless.",
                averaging="Arithmetic mean of defined well scores within date, then arithmetic mean of defined date scores within study. RMSE and R² are averaged as reported; R² is not recomputed from pooled MSE. A zero within-well null MSE makes R² undefined. Null entries are unavailable; coverage counts are summed well-specific observations and can repeat windows, events or tracks.",
                weights_sha256=weights.pop(), summary_sha256=files, cohorts={k: date_report(v) for k, v in cohorts.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = aggregate(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
