"""Compare CTMC post-cut kinetics without changing the cached state or readout."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist

from fit import ACTIONS, group, load_libraries, representation
from generator import fit, kernel


AGES = (0, 2, 4, 8)
MODES = ("stationary", "frozen_late", "always", "early", "late", "speed",
         "stationary_velocity", "early_velocity")


def aggregate(values, catalog, run, action, day):
    return group(values, catalog, run, action, day).mean(axis=0)


def forecast(p, rates, ages, origin=0):
    return np.stack([p @ kernel(rates, origin, t) for t in ages])


def fit_rates(hist, catalog, source, latest):
    start = aggregate(hist, catalog, source, "Dox", 8)
    valid_ages = [age for age in AGES[1:] if age <= latest]
    fitted = {name: [] for name in MODES}
    for action in ACTIONS:
        values = {age: aggregate(hist, catalog, source, action, 8 + age) for age in valid_ages}
        edges = [(start, 0, age, values[age]) for age in valid_ages]
        ongoing = [(values[a], a, b, values[b]) for a, b in zip(valid_ages[:-1], valid_ages[1:])]
        edges += ongoing
        base = fit(ongoing, "stationary")[0]
        fitted["frozen_late"].append(np.stack([base, base]))
        for mode in ("stationary", "always", "early", "late", "speed"):
            fitted[mode].append(fit(edges, mode, base))
        for mode in ("stationary", "early"):
            fitted[f"{mode}_velocity"].append(fit(edges, mode, base, "velocity"))
    return {name: np.stack(arms) for name, arms in fitted.items()}


def rmse(x):
    return float(np.sqrt(np.mean(x ** 2)))


def compare(prediction, actual, ages, actual_cut, predicted_cut):
    difference = prediction[1] - prediction[0] - (actual[1] - actual[0])
    has_both = np.isfinite(difference).all(axis=1)
    error = prediction - actual
    after_cut = error + (actual_cut - predicted_cut)[None, None, :]
    late = np.array(ages) >= 2
    late_error = np.diff(error[:, late], axis=1)
    return {
        "branch": rmse(difference[has_both]) if np.any(has_both) else None,
        "facts": rmse(error[np.isfinite(error)]),
        "change_from_D8": rmse(after_cut[np.isfinite(after_cut)]),
        "late_changes": rmse(late_error[np.isfinite(late_error)]) if np.isfinite(late_error).any() else None,
        "branch_by_age": [rmse(d) if valid else None for d, valid in zip(difference, has_both)],
    }


def direct_table(reads, catalog, source, ages, latest, extrapolate=False):
    src_age = [a for a in AGES if a <= latest]
    start = aggregate(reads, catalog, source, "Dox", 8)
    results = []
    for action in ACTIONS:
        y = np.stack([start] + [aggregate(reads, catalog, source, action, a + 8) for a in src_age[1:]])
        out = np.column_stack([np.interp(ages, src_age, v) for v in y.T])
        if extrapolate:
            outside = ages > src_age[-1]
            out[outside] += np.outer(ages[outside] - src_age[-1], (y[-1] - y[-2]) / (src_age[-1] - src_age[-2]))
        results.append(out)
    return np.stack(results)


def expose(actual, specimen, catalog, target):
    ages = np.array(sorted({s["day"] - 8 for s in catalog if s["run"] == target and s["action"] in ACTIONS}))
    y = np.full((len(ACTIONS), len(ages), 64), np.nan)
    for a, action in enumerate(ACTIONS):
        for i, t in enumerate(ages):
            r = group(actual, catalog, target, action, t + 8)
            if len(r):
                y[a, i] = r.mean(axis=0)[64:]
    groups = {}
    if specimen == "main":
        groups["main"] = np.ones(len(ages), dtype=bool)
    else:
        for name, idx in (("subday", ages < 2), ("interpolated", (ages > 2) & (ages < 8)),
                          ("extrapolated", ages > 8)):
            if np.any(idx):
                groups[name] = idx
    return ages, y, groups


def structural_test(catalog, hist, target):
    tests = []
    for action in ACTIONS:
        days = sorted({s["day"] for s in catalog if s["run"] == target and s["action"] == action} | {8})
        data = {d: group(hist, catalog, target, "Dox" if d == 8 else action, d) for d in days}
        for position, first in enumerate(days):
            for second in days[position + 1:]:
                third = 2 * second - first
                if third not in data:
                    continue
                gain = np.array([(np.sum(abs(c - b)) - np.sum(abs(b - a))) / 2
                                 for a, b, c in product(data[first], data[second], data[third])])
                step = (cdist(data[third], data[second], "cityblock").max() / 2)
                tests.append({"action": action, "days": [first, second, third],
                              "max_late_increment": float(step), "library_combinations": len(gain),
                              "min_increase": float(gain.min()), "max_increase": float(gain.max()),
                              "stationary_TV_floor": float(max(gain.min(), 0) / 4)})
    return sorted(tests, key=lambda item: item["stationary_TV_floor"], reverse=True)


def affine_oracle(rates, decoder, y, ages):
    matrices = np.stack([np.stack([kernel(pair, 0, age) for age in ages]) for pair in rates])
    design = ((matrices[1] - matrices[0]) @ decoder).transpose(1, 0, 2).reshape(6, -1)
    d = (y[1] - y[0]).ravel() - design[-1]
    delta = (design[:-1] - design[-1]).T
    estimate = np.linalg.lstsq(delta, d, rcond=1e-10)[0]
    return rmse(d - delta @ estimate)


def evaluate(catalog, extra, genes, matrices, source, target, reference, out):
    selected, hist, reads, decoder = representation(matrices, catalog, source)
    with np.load(reference / f"{source}_to_{target}.npz") as prior:
        assert np.array_equal(genes[selected], prior["genes"])
        assert np.max(abs(decoder - prior["decoder"])) < 1e-13
        start = prior["cached_no_order"]
        cut = prior["target_cut"]
        prefix = prior["prefix"]
        np.testing.assert_allclose(aggregate(hist, catalog, target, "Dox", 6) @ prefix, start)
        np.testing.assert_allclose(aggregate(hist, catalog, target, "Dox", 8), cut)
        old = {mode: prior[f"prediction_{mode}"][:, 64:].reshape(2, 3, 64)
               for mode in ("no_order", "cut_update")}
    all_catalog = catalog + extra
    positions = {mode: expose(reads, mode, files, target)
                 for mode, files in (("main", catalog), ("extra", extra))}
    state_at_d10 = [aggregate(hist, catalog, target, action, 10) for action in ACTIONS]
    observed = aggregate(reads, catalog, target, "Dox", 8)[64:]
    source_cut_rna = aggregate(reads, catalog, source, "Dox", 8)[64:]
    held_decoder = decoder[:, 64:]
    outfile = {"cached_start": start, "observed_cut": cut,
               "observed_cut_rna": observed, "decoder": held_decoder, "observed_D10": state_at_d10,
               "independent_genes": genes[selected][224:]}
    results = {"TV_tests": structural_test(all_catalog, hist, target), "fits": {}}
    for latest in (8, 4):
        trained = fit_rates(hist, catalog, source, latest)
        modes = {}
        for specimen, (ages, y, groups) in positions.items():
            names = {}
            outfile[f"{specimen}_ages"] = ages
            outfile[f"{specimen}_actual"] = y
            for label, rates in trained.items():
                outfile[f"{latest}_{label}_rates"] = rates
                for condition, initial in (("open", start), ("update_D8", cut)):
                    result = np.stack([forecast(initial, pair, ages) for pair in rates]) @ held_decoder
                    names[f"{label}_{condition}"] = result, initial @ held_decoder
            if specimen == "main" and latest == 8:
                names["legacy_discrete_open"] = old["no_order"], start @ held_decoder
                names["legacy_discrete_update_D8"] = old["cut_update"], cut @ held_decoder
            source_table = direct_table(reads, catalog, source, ages, latest)[:, :, 64:]
            line = direct_table(reads, catalog, source, ages, latest, extrapolate=True)[:, :, 64:]
            names["direct_persist"] = source_table, source_cut_rna
            names["direct_extrapolate"] = line, source_cut_rna
            names["direct_update_D8"] = source_table + (observed - source_cut_rna), observed
            names["direct_extrapolate_update_D8"] = line + (observed - source_cut_rna), observed
            for name, (prediction, anchor) in names.items():
                outfile[f"{latest}_{specimen}_{name}"] = prediction
            modes[specimen] = {tag: {name: compare(pred[:, mask], y[:, mask], ages[mask], observed, anchor)
                                    for name, (pred, anchor) in names.items()} for tag, mask in groups.items()}
        actual = positions["main"][1]
        d10 = np.stack([aggregate(reads, catalog, target, a, 10)[64:] for a in ACTIONS])
        d10_updates = {}
        for label, rates in trained.items():
            keep_age = np.stack([forecast(p, rate, [4, 8], origin=2)
                                 for p, rate in zip(state_at_d10, rates)]) @ held_decoder
            reset = np.stack([forecast(p, rate, [2, 6])
                              for p, rate in zip(state_at_d10, rates)]) @ held_decoder
            outfile[f"{latest}_{label}_keep_D10"] = keep_age
            outfile[f"{latest}_{label}_reset_D10"] = reset
            predicted_cut = np.array(state_at_d10) @ held_decoder
            change = (actual[:, 1:] - d10[:, None, :])
            d10_updates[label] = {"clock_kept": rmse(keep_age - predicted_cut[:, None, :] - change),
                                  "clock_reset": rmse(reset - predicted_cut[:, None, :] - change)}
        results["fits"][str(latest)] = {"scores": modes, "update_D10_change": d10_updates,
                                      "affine_floors": {k: affine_oracle(v, held_decoder, actual, AGES[1:])
                                                        for k, v in trained.items()}}
    np.savez_compressed(out / f"{source}_to_{target}.npz", **outfile)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("extra", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    catalog, genes, matrices = load_libraries(args.data)
    extra = json.loads((args.extra / "manifest.json").read_text())
    for row in extra:
        key = row["sample"]
        idx = {gene: i for i, gene in enumerate(np.load(args.extra / f"{key}_genes.npy"))}
        matrix = sparse.load_npz(args.extra / f"{key}.npz")
        matrices[key] = matrix[:, [idx[g] for g in genes]].tocsr()
    scores = {f"{a}_to_{b}": evaluate(catalog, extra, genes, matrices, a, b, args.reference, args.out)
              for a, b in (("dense", "pilot"), ("pilot", "dense"))}
    (args.out / "scores.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
