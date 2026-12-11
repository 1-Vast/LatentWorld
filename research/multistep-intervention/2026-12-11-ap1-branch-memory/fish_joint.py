"""Held-culture diagnostic for excess within-cell RNA coexpression in Figure 3b."""

import argparse
from collections import defaultdict
import gzip
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from audit_fish import group_key, sheet_rows
from fish_midpoint import CHANNELS, UNITS, verify_design


HISTORY = np.array([1, 0, 1])  # D→vehicle, V→trametinib, D→trametinib
ACTION = np.array([0, 1, 1])
N_SHUFFLES = 32


def read_cells(path):
    wb = load_workbook(path, read_only=True, data_only=True)
    names, _, rows = sheet_rows(wb["Figure 3b"], {"dataset_identifier", "sample_identifier"})
    idx = [names.index(f"{ch}_areanorm_RNApermicron2") for ch in CHANNELS]
    xy, area = names.index("XY"), names.index("micron2")
    grouped = defaultdict(list)
    for row in rows:
        key = group_key(dict(zip(names, row)))
        if key is None or key[0] not in UNITS or key[1] not in range(1, 6):
            continue
        values = [row[col] for col in [*idx, area]]
        if all(isinstance(v, (int, float)) and np.isfinite(v) for v in values) and values[-1] > 0:
            grouped[key].append((*values, str(row[xy])))
    wb.close()
    k = min(len(grouped[i, j]) for i in UNITS for j in range(1, 6)) // 2
    if k < 2:
        raise ValueError("An enrolled well has too few complete cells for a disjoint half.")
    panels = {name: {} for name in ("all", "A", "B")}
    coverage = {}
    for i, unit in enumerate(UNITS):
        for arm in range(5):
            row = grouped[unit, arm + 1]
            values = np.array([r[:4] for r in row], dtype=float)
            fields = np.array([r[4] for r in row])
            generator = np.random.default_rng([20261211, unit, arm])
            ids = generator.permutation(len(values))
            coverage[f"{unit}_{arm + 1}"] = {}
            for label, selected in [("all", np.arange(len(ids))), ("A", ids[:k]), ("B", ids[k:2*k])]:
                areas, field = values[selected, 3], fields[selected]
                _, field_id = np.unique(field, return_inverse=True)
                _, strata = np.unique(2 * field_id + (areas > np.median(areas)), return_inverse=True)
                sizes = np.bincount(strata)
                groups = [np.flatnonzero(strata == group) for group in range(len(sizes))]
                # The same row permutations are used for every outer fold; thresholds still use its training cut.
                order = None
                if label == "all" and arm < 2:
                    order = np.zeros((N_SHUFFLES, len(selected), 2), dtype=int)
                    for draw in range(N_SHUFFLES):
                        for ch in range(2):
                            for group in groups:
                                order[draw, group, ch] = generator.permutation(group)
                panels[label][i, arm] = (values[selected, :3], strata, sizes, order)
                coverage[f"{unit}_{arm + 1}"][label] = {
                    "n": len(selected), "xy_count": len(np.unique(field)),
                    "xy_missing_cells": int(np.sum(field == "None")),
                    "strata": len(groups), "movable_cells": int(sizes[sizes > 1].sum()),
                }
    return panels, k, coverage


def thresholds(panel, train):
    wells = [panel[i, arm][0] for i in train for arm in range(2)]
    data = np.vstack(wells)
    weights = np.concatenate([np.full(len(w), 1 / len(w)) for w in wells])
    out = []
    for column in data.T:
        order = np.argsort(column, kind="stable")
        j = np.searchsorted(weights[order].cumsum(), weights.sum() / 2)
        out.append(column[order[j]])
    return np.asarray(out)


def coin_high(flags):
    a, b, c = np.moveaxis(flags, -1, 0)
    return (a*b + a*c + b*c).mean(axis=-1) / 3


def describe(panel, threshold, shuffles=False):
    values = np.empty((len(UNITS), 5, 5))
    null = np.empty((N_SHUFFLES, len(UNITS), 2)) if shuffles else None
    for (i, arm), (raw, strata, sizes, order) in panel.items():
        f = (raw > threshold).astype(float)
        p = f.mean(0)
        rates = np.stack([np.bincount(strata, weights=v) / sizes for v in f.T], axis=-1)
        a, b, c = rates.T
        expected = (sizes @ (a*b + a*c + b*c)) / (3 * len(f))
        values[i, arm] = [*p, expected, coin_high(f) - expected]
        if shuffles and arm < 2:
            reordered = np.stack([np.broadcast_to(f[:, 0], order[:, :, 0].shape),
                                  f[order[:, :, 0], 1], f[order[:, :, 1], 2]], axis=-1)
            if not np.allclose(reordered.mean(1), p, rtol=0, atol=1e-13):
                raise AssertionError("Channel shuffle changed a marginal.")
            for level in range(len(sizes)):
                mask = strata == level
                if not np.array_equal(reordered[:, mask].sum(1), np.tile(f[mask].sum(0), (len(reordered), 1))):
                    raise AssertionError("Channel shuffle changed a stratum marginal.")
            null[:, i, arm] = coin_high(reordered) - expected
    return values, null


def q_value(arr):
    return arr[..., 3] + arr[..., 4]


def branch(late):
    return np.stack([late[..., 2] - late[..., 0], late[..., 2] - late[..., 1]], axis=-1)


def ridge_blocks(blocks):
    """One shared ridge penalty fixes the total slope degrees of freedom over blocks."""
    svd = [np.linalg.svd(x, full_matrices=False) for x, _ in blocks]
    largest = max(float(s[0]) for _, s, _ in svd)
    if largest == 0:
        return [np.zeros(x.shape[1]) for x, _ in blocks], 0.0
    active = [s > largest * 1e-12 for _, s, _ in svd]
    eig = np.concatenate([(s[keep] / largest) ** 2 for (_, s, _), keep in zip(svd, active)])
    penalty = 0.0
    if len(eig) > 2:
        low, high = 0.0, float(eig.sum())
        for _ in range(50):
            mid = (low + high) / 2
            if (eig / (eig + mid)).sum() > 2:
                low = mid
            else:
                high = mid
        penalty = high
    weights = []
    for (u, s, vt), keep, (_, y) in zip(svd, active, blocks):
        active_s = s[keep]
        shrink = active_s / (active_s**2 + penalty * largest**2)
        weights.append((vt[keep].T * shrink) @ (u[:, keep].T @ y))
    return weights, float((eig / (eig + penalty)).sum())


def fit_predict(early, late, train, test, source=None):
    """Early panels contain real cut values or a predeclared within-well channel shuffle."""
    mu = late[train].mean(0)
    mean_x = early[train].mean(0)
    mean_cut = q_value(mean_x)
    own = early[test].copy()
    if source is not None:
        own[..., 4] = early[source, :, 4]
    results = {"open": (np.tile(mu, (len(test), 1)), None, np.tile(mean_cut, (len(test), 1)))}
    fits = {"route_mean": mu, "cut_mean": mean_x}
    for kind, d in [("marginal", 4), ("joint", 5)]:
        train_e = (early[train] - mean_x)[..., :d]
        scale = np.sqrt(np.mean(train_e**2, axis=(0, 1)))
        scale[scale <= 1e-12] = 1
        train_e = train_e / scale
        e = (own - mean_x)[..., :d] / scale
        u0 = own[..., 3] + (own[..., 4] if kind == "joint" else mean_x[:, 4])
        residual = late[train] - mu
        for model, groups in [("shared", ACTION), ("route_direct", np.arange(3))]:
            blocks = []
            groups_unique = np.unique(groups)
            for group in groups_unique:
                routes = np.flatnonzero(groups == group)
                x = np.concatenate([train_e[:, HISTORY[r]] for r in routes])
                y = np.concatenate([residual[:, r] for r in routes])
                blocks.append((x, y))
            w, edf = ridge_blocks(blocks)
            endpoint = mu + np.stack([e[:, h] @ w[g] for h, g in zip(HISTORY, groups)], axis=1)
            name = model + "_" + kind
            if model == "shared":
                # The history state and anchor are written once before either suffix is applied.
                anchor = u0.copy()
                velocity = (endpoint - anchor[:, HISTORY]) / 14
                first_seven = anchor[:, HISTORY] + 7 * velocity
                composed = first_seven + 7 * velocity
                if not np.allclose(composed, endpoint, rtol=0, atol=1e-12):
                    raise AssertionError("A split interval failed to reproduce its saved-state endpoint.")
            results[name] = (endpoint, None, u0)
            fits[name] = {"weights": w, "scale": scale, "edf": edf}
        x = [train_e[:, 1], train_e.reshape(len(train), -1)]
        xt = [e[:, 1], e.reshape(len(test), -1)]
        observed = branch(late[train])
        center = observed.mean(0)
        w, edf = ridge_blocks([(v, observed[:, j] - center[j]) for j, v in enumerate(x)])
        name = "contrast_direct_" + kind
        results[name] = (None, center + np.stack([v @ z for v, z in zip(xt, w)], axis=1), None)
        fits[name] = {"weights": w, "scale": scale, "center": center, "edf": edf}
    return results, fits


def json_value(obj):
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def score_errors(errors):
    by_unit = {}
    for model, items in errors.items():
        grouped = defaultdict(lambda: defaultdict(list))
        for unit, metrics in items:
            for key, val in metrics.items():
                grouped[key][unit].append(np.mean(np.square(val)))
        by_unit[model] = {}
        for key, groups in grouped.items():
            mse = [float(np.mean(groups[i])) for i in range(len(UNITS))]
            by_unit[model][key] = {"rmse": float(np.sqrt(np.mean(mse))), "culture_mse": mse}
    return by_unit


def record(results, test, late, true_cut, errors):
    observed = branch(late[test])
    stored = {}
    for model, (endpoint, contrast, cut) in results.items():
        if contrast is None:
            contrast = branch(endpoint)
        diff = contrast - observed
        for j, unit in enumerate(test):
            measurements = {"B": diff[j, 0], "H": diff[j, 1]}
            if endpoint is not None:
                measurements["endpoint"] = endpoint[j] - late[unit]
                measurements["change"] = (endpoint[j] - cut[j, HISTORY]) - (late[unit] - true_cut[unit, HISTORY])
            errors[model].append((int(unit), measurements))
        stored[model] = {"endpoint": endpoint, "branch_BH": contrast, "cut": cut}
    return stored


def centered_halves(a, b, train, test_id):
    return a[test_id] - a[train].mean(0), b[test_id] - b[train].mean(0)


def half_reliability(observations):
    rows = {}
    for key, vals in observations.items():
        v = np.asarray(vals)
        a, b = v[:, 0], v[:, 1]
        cross = float(np.mean(a*b))
        total = float(np.mean((a*a+b*b)/2))
        rows[key] = {"cross": cross, "half_energy": total,
                     "cross_over_energy": cross / total if total > 0 else None}
    return rows


def experiment(cells, out):
    all_errors, half_errors, own_errors, swap_errors = [defaultdict(list) for _ in range(4)]
    shuffle_errors = [defaultdict(list) for _ in range(N_SHUFFLES)]
    halves_evidence = defaultdict(list)
    indices = np.arange(len(UNITS))
    records = []
    for held in indices:
        test, train = np.array([held]), indices[indices != held]
        for budget, opposite in [("all", "all"), ("A", "B"), ("B", "A")]:
            threshold = thresholds(cells[budget], train)
            all_f, null = describe(cells["all"], threshold, shuffles=budget == "all")
            a, _ = describe(cells["A"], threshold)
            b, _ = describe(cells["B"], threshold)
            summaries = {"all": all_f, "A": a, "B": b}
            early = summaries[budget][:, :2]
            late = q_value(all_f[:, 2:])
            truth = q_value(summaries[opposite][:, :2])
            predictions, fits = fit_predict(early, late, train, test)
            errors = all_errors if budget == "all" else half_errors
            item = {"budget": budget, "held": int(UNITS[held]), "threshold": threshold,
                    "early": early, "late": late, "cut_score": truth, "fits": fits,
                    "forecasts": record(predictions, test, late, truth, errors)}
            if budget == "all":
                for key, va, vb in [
                    ("early_J", a[:, :2, 4], b[:, :2, 4]),
                    ("early_q", q_value(a[:, :2]), q_value(b[:, :2])),
                    ("late_B", branch(q_value(a[:, 2:]))[:, 0], branch(q_value(b[:, 2:]))[:, 0]),
                    ("late_H", branch(q_value(a[:, 2:]))[:, 1], branch(q_value(b[:, 2:]))[:, 1]),
                ]:
                    halves_evidence[key].append(centered_halves(va, vb, train, held))
                nulls = []
                for draw in range(N_SHUFFLES):
                    shuffled = early.copy()
                    shuffled[..., 4] = null[draw]
                    predictions, fits = fit_predict(shuffled, late, train, test)
                    retained = {m: triple for m, triple in predictions.items() if m.endswith("_joint")}
                    nulls.append({"draw": draw, "early_J": null[draw], "fits": {m: fits[m] for m in retained},
                                  "forecasts": record(retained, test, late, truth, shuffle_errors[draw])})
                item["channel_shuffle"] = nulls
                item["half_statistics"] = {"A": a, "B": b}
            records.append(item)

    pair_records = []
    for pair in combinations(indices, 2):
        test = np.asarray(pair)
        train = np.setdiff1d(indices, test)
        threshold = thresholds(cells["all"], train)
        values, _ = describe(cells["all"], threshold)
        early, late = values[:, :2], q_value(values[:, 2:])
        paired = {"units": [UNITS[i] for i in test], "threshold": threshold, "early": early, "late": late}
        for label, perm, errors in [("own", test, own_errors), ("exchanged", test[::-1], swap_errors)]:
            predictions, fits = fit_predict(early, late, train, test, source=perm)
            joint = {m: v for m, v in predictions.items() if m.endswith("_joint")}
            paired[label] = record(joint, test, late, q_value(early), errors)
        paired["fits"] = fits
        pair_records.append(paired)

    null_scores = [score_errors(err) for err in shuffle_errors]
    scores = score_errors(all_errors)
    null_summary = {}
    for name in null_scores[0]:
        null_summary[name] = {}
        for key in ("B", "H"):
            draw_mse = np.asarray([s[name][key]["culture_mse"] for s in null_scores])
            own_mse = np.asarray(scores[name][key]["culture_mse"])
            null_summary[name][key] = {
                "rmse": np.sqrt(draw_mse.mean()), "draw_rmse_range": [np.sqrt(draw_mse.mean(1)).min(),
                                                                       np.sqrt(draw_mse.mean(1)).max()],
                "culture_mse": draw_mse.mean(0), "draws_original_better": (own_mse.mean() < draw_mse.mean(1)).sum(),
                "cultures_original_better": (own_mse < draw_mse.mean(0)).sum(),
            }
    with gzip.open(out / "fish_joint_forecasts_weights.json.gz", "wt", encoding="utf-8") as handle:
        json.dump({"culture_order": UNITS, "full_and_halves": records, "paired": pair_records,
                   "shuffle_scores": null_scores}, handle, default=json_value, allow_nan=False)
    return {"culture_order": UNITS, "original": scores, "equal_half_budget": score_errors(half_errors),
            "half_reliability": half_reliability(halves_evidence), "within_strata_channel_shuffle": null_summary,
            "hold_two_own_J": score_errors(own_errors), "hold_two_exchanged_J": score_errors(swap_errors),
            "models": {"route_order": ["D_vehicle", "V_tram", "D_tram"],
                       "B": "D_tram - D_vehicle", "H": "D_tram - V_tram",
                       "J": "observed pair co-exceedance minus within-XY and area independent expectation"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if audit["workbook_sha256"] != "3ac13680705806ec6efba1cf72553af78e1957f5f7338b19beba2bb2b13153ba":
        raise ValueError("Unexpected raw workbook identity.")
    verify_design(args.workbook, audit)
    cells, k, coverage = read_cells(args.workbook)
    args.out.mkdir(parents=True, exist_ok=True)
    scores = experiment(cells, args.out)
    scores.update({"K": k, "complete_cell_coverage": coverage, "source_sha256": audit["workbook_sha256"]})
    (args.out / "fish_joint_scores.json").write_text(json.dumps(scores, default=json_value, indent=2,
                                                               allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
