"""Replay predictions and audit protected measurements and interval dual bounds."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linprog

from emond import evaluate as evaluate_emond, measurement
from mda import dataset, evaluate
from rank_audit import observable
from rectangles import SUFFIXES, read_assay


def verify_predictions(primary):
    maximum = 0.
    checked = 0
    for file in sorted(primary.glob("rest*_fit*.npz")):
        with np.load(file) as archive:
            for label in ("rank1", "rank2", "rank3", "diagonal", "velocity"):
                A = archive[f"generator_{label}"]
                E = archive[f"basis_{label}"]
                for budget in ("open", "actual_cut", "measured", "swap"):
                    latent = archive[f"state_{label}_{budget}"]
                    pred = archive[f"forecast_{label}_{budget}"]
                    raw = []
                    for z in latent:
                        read = solve_ivp(lambda t, x: A.T @ x / 5, (2, 10), z,
                                         t_eval=[5, 10], rtol=1e-11, atol=1e-13)
                        raw.append(read.y.T @ E.T)
                    actual = np.array(raw) + archive["template"]
                    maximum = max(maximum, np.max(abs(actual - pred)))
                    checked += pred.size
    assert maximum < 1e-9
    return {"maximum_error": float(maximum), "replayed_values": checked}


def mda_leakage(book, primary, scratch):
    w, y, b, keys = dataset(book)
    outer = scratch / "mda"
    outer.mkdir()
    results = {"endpoint_overwritten": 0, "probe_overwritten_open": 0}
    for name in results:
        alternate = outer / name
        alternate.mkdir()
        changed = y.copy()
        # First-pause=5 is never seen in this fold.
        cut = keys[:, 1] == 5
        if name == "endpoint_overwritten":
            changed[:, 3] += 200.
            changed[cut, 2] -= 100.
        else:
            changed[cut, :2] += 50.
        revised = evaluate(changed, w, b, keys, 3, alternate, holds=(5,))[5][0]
        with np.load(primary / "rest5_fit3.npz") as old:
            check = []
            for key, pred in revised.items():
                if name == "endpoint_overwritten" or key.endswith(("_open", "_actual_cut")) or key.startswith("common"):
                    check.append(float(np.max(abs(pred - old[f"forecast_{key}"]))))
            assert max(check) < 5e-8
            results[name] = {"arrays": len(check), "maximum_difference": max(check)}
    return results


def emond_leakage(root):
    data = measurement(root)
    hold = [r for r in data if "T47D" in r["system"]]
    train = [r for r in data if "T47D" not in r["system"]]
    method = evaluate_emond(train, hold)[1]
    changed = [dict(r, target=r["target"] + 100, observed=-20 * r["observed"], area=r["area"] + 27)
               for r in hold]
    protect = evaluate_emond(train, changed)[1]
    assert all(np.array_equal(method[name], protect[name]) for name in method)
    changed_probe = [dict(r, probe=r["probe"] + 10) for r in hold]
    later = evaluate_emond(train, changed_probe)[1]
    assert np.array_equal(later["open"], method["open"])
    assert not np.array_equal(later["shared_probe"], method["shared_probe"])
    return {"protected_forecast_arrays": len(method), "held_menu_count": len({(r["dose"], r["mix"]) for r in hold})}


def lp_dual(book, bounds):
    _, final = read_assay(book)
    table = observable(final, "raw_per_10000")[:, :, [0, 2]]
    values = []
    for k, pairs, follow in ((1, [(1, 0)], (2, 5)), (2, [(1, 0), (2, 0)], (2, 10))):
        X = table[:, [SUFFIXES.index(x) for x in pairs]]
        y = table[:, SUFFIXES.index(follow)]
        n = len(y)
        costs = np.r_[y[:, 1], -y[:, 0]]
        dual = []
        for sign in product((-1, 1), repeat=k):
            shape = X * np.array(sign)[None, :, None]
            A = np.r_[shape.min(axis=-1), -shape.max(axis=-1)]
            constraints = np.column_stack([A, -np.ones(2*n)])
            fit = linprog(costs, A_ub=-constraints.T, b_ub=np.r_[np.zeros(k), 1.],
                          A_eq=np.r_[np.ones(n), -np.ones(n)][None], b_eq=[0.],
                          bounds=[(0., None)] * (2*n), method="highs")
            assert fit.success
            dual.append(-fit.fun)
        reference = bounds["raw_per_10000"][str(k)][f"{follow[0]}_{follow[1]}"]["gap"]
        assert abs(min(dual) - reference) < 1e-9
        values.append({"probe_count": k, "later_query": follow, "minimum_dual_gap": min(dual)})
    return values


def score_bounds(primary):
    report = json.loads((primary / "scores.json").read_text())["3"]
    lower, upper, count = 0., 0., 0
    changed_by_fold = {}
    for fold in sorted(primary.glob("rest*_fit3.npz")):
        with np.load(fold) as data:
            p, q = [data[f"forecast_{name}"][:, -1].ravel()
                    for name in ("velocity_measured", "direct_measured_persist")]
            wells = data["wells"][:, -1].reshape(-1, 2, 3)
            changed = 0
            for a, b, outcome in zip(p, q, wells):
                def beta(contrast):
                    return .5 if abs(contrast) <= 1e-12 else float(contrast > 0)

                leverage = beta(a) - beta(b)
                changed += int(leverage != 0)
                values = [leverage * (first-second) for first, second in product(*outcome)
                          if np.isfinite(first) and np.isfinite(second)]
                lower += min(values)
                upper += max(values)
                count += 1
            changed_by_fold[fold.stem] = changed
    expected = report["velocity_measured"]["10"]["gain_vs_measured_direct_bounds"]
    calculated = np.array([lower, upper]) / count
    assert max(abs(calculated - expected)) < 1e-13
    return {"policy_comparisons": count, "changed_by_fold": changed_by_fold, "bounds": calculated.tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("workbook", type=Path)
    p.add_argument("mda_primary", type=Path)
    p.add_argument("emond_source", type=Path)
    p.add_argument("bound", type=Path)
    p.add_argument("scratch", type=Path)
    args = p.parse_args()
    args.scratch.mkdir(exist_ok=False)
    results = {"replay": verify_predictions(args.mda_primary),
               "mda_leakage": mda_leakage(args.workbook, args.mda_primary, args.scratch),
               "emond_leakage": emond_leakage(args.emond_source),
               "probe_coverage_dual": lp_dual(args.workbook, json.loads(args.bound.read_text())),
               "held_recovery_policy": score_bounds(args.mda_primary)}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
