"""Six-culture RNA workflow for observed-response-constrained compression."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from allowed import methods, reader_set
from fish_joint import ACTION, HISTORY, read_cells, thresholds
from fish_midpoint import UNITS, verify_design
from kernel import BITS, QREAD, fit_one, histograms, ridge_predict


READERS = np.column_stack([BITS, QREAD])
HELD = BITS.prod(1)
FOLDS = {"known": (0, 1, 2), "hold_DT": (0, 1), "hold_VT": (0, 2)}


def target_ranges(p, allowed):
    lo, hi = [], []
    for arm in allowed:
        lo.append(np.array([p @ reader.extreme(-p) for reader in arm]))
        hi.append(np.array([p @ reader.extreme(p) for reader in arm]))
    return np.stack(lo), np.stack(hi)


def save_metrics(values, actual, error, coverage):
    primary = (values[2] - values[0]) - (actual[2] - actual[0])
    same_suffix = (values[2] - values[1]) - (actual[2] - actual[1])
    return {
        "action_difference_mse": float((primary @ QREAD)**2),
        "history_difference_mse": float((same_suffix @ QREAD)**2),
        "joint_external_mse": float((primary @ HELD)**2),
        "distribution_mse": float(np.mean((values - actual)**2)),
        "protected_error": error,
        "range_width": coverage[0],
        "range_hits": coverage[1],
        "range_count": coverage[2],
    }


def run(workbook, audit, out):
    verify_design(workbook, json.loads(audit.read_text(encoding="utf-8")))
    panels, half_cells, coverage = read_cells(workbook)
    out.mkdir(exist_ok=True, parents=True)
    all_rows = []
    for j, unit in enumerate(UNITS):
        train = np.delete(np.arange(len(UNITS)), j)
        gates = thresholds(panels["all"], train)
        h = {name: histograms(panel, gates) for name, panel in panels.items()}
        actual = h["all"][j, 2:]
        measured = h["all"][j, :2].copy()
        for fold, routes in FOLDS.items():
            kernels, readers, permuted, bounds, ranks = [], [], [], [], []
            direct = np.zeros_like(actual)
            for a in (0, 1):
                use = np.array([r for r in routes if ACTION[r] == a])
                unit_idx = np.repeat(train, len(use))
                train_routes = np.tile(use, len(train))
                groups = (unit_idx, train_routes + 2)
                x = h["all"][unit_idx, HISTORY[train_routes]]
                y = h["all"][groups]
                k, _ = fit_one(x, y, "independent")
                kernels.append(k)
                scale = .5 * np.median(np.abs((h["A"][groups] - h["B"][groups]) @ READERS), axis=0)
                allowed, radius = reader_set(x, y @ READERS, k @ READERS, scale)
                readers.append(allowed)
                baseline = x @ k @ READERS
                residual = (y @ READERS - baseline).reshape(len(train), len(use), -1)
                shuffled = baseline + np.roll(residual, 1, axis=0).reshape(baseline.shape)
                control, _ = reader_set(x, shuffled, k @ READERS, scale)
                permuted.append(control)
                bounds.append(radius)
                ranks.append(int(np.linalg.matrix_rank(x)))
                direct[ACTION == a] = ridge_predict(x, y, measured[HISTORY[ACTION == a]])

            # Read both arms from the same D-history state before scoring any target.
            forward = [k @ READERS for k in kernels]
            for budget in (3, 5):
                state_runs = [methods(p, budget, BITS, forward, readers, permuted) for p in measured]
                forecasts = {"same_information_direct": direct}
                for name in state_runs[0][0]:
                    forecasts[name] = np.stack([state_runs[his][0][name][0] @ kernels[a]
                                                for his, a in zip(HISTORY, ACTION)])
                y = actual @ READERS
                ranges = np.array([target_ranges(p, readers) for p in measured])
                lo, hi = ranges[HISTORY, 0, ACTION], ranges[HISTORY, 1, ACTION]
                coverage = (float(np.mean(hi - lo)),
                            int(np.count_nonzero((y >= lo - 1e-8) & (y <= hi + 1e-8))),
                            int(y.size))
                archive = {"kernels": kernels, "actual": actual, "measured": measured,
                           "gates": gates, "lower": lo, "upper": hi}
                for name, forecast in forecasts.items():
                    error = float("nan") if name not in state_runs[0][0] else state_runs[1][1][name]
                    values = save_metrics(forecast, actual, error, coverage)
                    all_rows.append(dict(culture=int(unit), fold=fold, budget=budget, model=name,
                                         source_rank_V=ranks[0], source_rank_T=ranks[1],
                                         source_radius_V=float(np.mean(bounds[0])),
                                         source_radius_T=float(np.mean(bounds[1])), **values))
                    archive[name] = forecast
                    if name in state_runs[0][0]:
                        archive[name + "_cut"] = [run[0][name][0] for run in state_runs]
                        archive[name + "_iterations"] = [run[0][name][1] for run in state_runs]
                np.savez_compressed(out / f"fish_{unit}_{fold}_K{budget}.npz", **archive)
    with (out / "FISH_RESULTS.csv").open("w", newline="") as file:
        table = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        table.writeheader()
        table.writerows(all_rows)
    (out / "fish_coverage.json").write_text(json.dumps(dict(half_cells=half_cells, wells=coverage),
                                                      indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.workbook, args.audit, args.out)
