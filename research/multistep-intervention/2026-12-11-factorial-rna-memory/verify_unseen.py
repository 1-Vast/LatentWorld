"""Replay archived held-participant/held-4h-arm predictions against the original RNA panel."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-8, rtol=2e-7, equal_nan=True)


def interaction(x):
    return (x[3] - x[2]) - (x[1] - x[0])


def guard_real_fit(y, rows, unit, arm, genes, archive):
    from unseen_branch import fit_query

    train_ok = np.ones(len(y), bool)
    train_ok[rows[unit]] = False
    train_ok[rows[:, 2, arm]] = False
    access = set()

    class Guard:
        def __getitem__(self, key):
            if isinstance(key, tuple):
                selected, cols = (np.asarray(k).ravel() for k in key)
            else:
                selected, cols = np.asarray(key).ravel(), None
            for row in selected:
                if train_ok[row] or row in rows[unit, 0]:
                    continue
                if row not in rows[unit, 1] or cols is None or not np.isin(cols, genes).all():
                    raise AssertionError(f"Forbidden expression access at source row {row}")
            access.update(selected.tolist())
            return y[key]

    result = fit_query(Guard(), rows, unit, arm)
    expected = set(np.flatnonzero(train_ok)) | set(rows[unit, :2].ravel())
    assert access == expected
    for k, v in result.items():
        close(v, archive[k])


def audit(f, y, rows, unit, arm, probe):
    other = np.arange(len(rows)) != unit
    seen = np.delete(np.arange(4), arm)
    early_rows, late_rows = rows[other, :2], rows[other, 2][:, seen]
    for key, val in (("training_early", early_rows), ("training_late", late_rows),
                     ("held", unit), ("omitted", arm), ("seen", seen)):
        np.testing.assert_array_equal(f[key], val)
    visible = np.concatenate([early_rows.ravel(), late_rows.ravel()])
    assert len(np.unique(visible)) == 66 and not np.isin(rows[unit], visible).any()
    assert not np.isin(rows[:, 2, arm], visible).any()
    baseline = np.asarray(y[rows[other, 0]], float)
    axis = np.flatnonzero(np.isfinite(y[visible]).all(0) & (baseline.mean((0, 1)) > np.log(2.)))
    np.testing.assert_array_equal(axis, f["score"])
    t0 = baseline[..., axis]
    t1 = np.asarray(y[rows[other, 1]][..., axis], float)
    a, b = t1.mean(0)[seen], y[late_rows][..., axis].astype(float).mean(0)
    cut_mean = t1.mean(0)
    start_mean = t0.reshape(6, 2, 2, -1).mean((0, 2))
    start = y[rows[unit, 0]][:, axis]
    start = np.where(np.isfinite(start), start, t0.mean(0)).reshape(2, 2, -1).mean(1)
    cut = cut_mean + (start - start_mean).repeat(2, axis=0)
    deviation = t1 - cut_mean
    markers = np.argsort(-deviation.var((0, 1)), kind="stable")[:15]
    np.testing.assert_array_equal(markers, f["marker"])
    assert len(set(markers)) == 15
    train_start = t0.reshape(6, 2, 2, -1).mean(2) - start_mean
    residual = (deviation - train_start.repeat(2, axis=1)).reshape(24, -1)
    left, singular, right = np.linalg.svd(residual[:, markers], full_matrices=False)
    penalty = np.sum(singular**2)/15 + 1e-8
    gain = (right.T * (singular/(singular**2+penalty))) @ (left.T @ residual)
    obs = y[np.ix_(rows[unit, 1], axis[markers])]
    update = cut + np.where(np.isfinite(obs), obs - cut[:, markers], 0.) @ gain
    for key, value in (("gain", gain), ("cuts", cut), ("updated", update),
                       ("base_x", a.mean(0)), ("base_y", b.mean(0))):
        close(f[key], value)
    # Independent interpolation via an SVD of the centered three source points.
    centered = a - a.mean(0)
    left, singular, right = np.linalg.svd(centered, full_matrices=False)
    assert singular[1] > 1e-8 and singular[2] < 1e-9 * singular[0]
    basis = right[:2]
    push = (left[:, :2].T @ (b-b.mean(0))) / singular[:2, None]
    close(b.mean(0) + (centered @ basis.T) @ push, b)
    X, Y = a[:2]-a[2], b[:2]-b[2]
    close(f["X"], X)
    close(f["Y"], Y)
    close(f["dual"], np.linalg.pinv(X).T)
    coeff = np.array([1, -1, -1, 1])
    additive = np.empty_like(cut)
    additive[seen] = b
    additive[arm] = -(coeff[seen] @ b)/coeff[arm]
    close(interaction(additive), 0.)
    truth, read1 = (y[np.ix_(rows[unit, t], axis)] for t in (2, 1))
    close(f["truth"], truth)
    close(f["truth_1h"], read1)
    held_ok = np.isfinite(truth).all(0) & np.isfinite(read1).all(0)
    nonmarker = np.setdiff1d(np.arange(len(axis)), markers)
    test = nonmarker[held_ok[nonmarker]]
    np.testing.assert_array_equal(f["keep"], nonmarker)
    np.testing.assert_array_equal(f["valid_scored"], test)
    assert len(test) and not np.intersect1d(markers, test).size
    if probe:
        guard_real_fit(y, rows, unit, arm, axis[markers], f)
    scores = {}
    for budget, c in (("open", cut), ("obs15", update)):
        coords = (c - a.mean(0)) @ basis.T
        perpendicular = c - a.mean(0) - coords @ basis
        close(perpendicular @ basis.T, 0.)
        fixed = b.mean(0) + coords @ push
        predictions = {"secant_0.0": fixed, "secant_0.5": fixed + .5*perpendicular,
                       "secant_1.0": fixed + perpendicular,
                       "prior_carry": c + (b.mean(0)-a.mean(0)), "add": additive + (c-cut_mean)}
        for method, prediction in predictions.items():
            close(prediction, f[budget + "_" + method])
            error = prediction - truth
            same = arm // 2 * 2
            for metric, v in (("omitted_endpoint", error[arm]), ("late_change", error[arm] - (c-read1)[arm]),
                              ("double_difference", interaction(error)),
                              ("within_history_branch", error[same+1]-error[same])):
                scores[budget, method, metric] = float(np.square(v[test]).mean())
    q = interaction(cut)
    residual = q - (q @ basis.T) @ basis
    return scores, float((residual @ residual)/max(q @ q, 1e-15)), len(test)


def main(panel, out):
    with np.load(panel, allow_pickle=False) as p:
        y, names = p["expression"], np.unique(p["unit"].astype(str))
        layout = {(str(u), int(t), 2*int(h)+int(a)): i for i, (u,t,h,a) in
                  enumerate(zip(p["unit"], p["stage"], p["history"], p["action"]))}
        assert len(layout) == len(y) == 84 and len(names) == 7 and len(np.unique(p["gsm"])) == 84
    rows = np.array([[[layout[u,t,a] for a in range(4)] for t in range(3)] for u in names])
    report = json.loads((out/"summary.json").read_text())
    actual, per = {}, defaultdict(lambda: defaultdict(list))
    coverage = []
    outside = {(r["held"], int(r["arm"])): r["interaction_outside_fraction"] for r in report["folds"]}
    assert len(outside) == 28 and len(list(out.glob("held*_arm*.npz"))) == 28
    for i, name in enumerate(names):
        for arm in range(4):
            with np.load(out/f"held{i}_arm{arm}.npz", allow_pickle=False) as f:
                scores, ratio, count = audit(f, y, rows, i, arm, probe=(i == arm))
            close(ratio, outside[name, arm])
            coverage.append(count)
            for key, mse in scores.items():
                actual[(name, arm) + key] = mse
                per[key][name].append(mse)
    with (out/"losses.csv").open(newline="") as h:
        records = list(csv.DictReader(h))
    saved = {(r["unit"], int(r["cell"]), r["budget"], r["method"], r["metric"]): float(r["mse"]) for r in records}
    assert len(records) == len(saved) == 1120 and saved.keys() == actual.keys()
    for key in saved:
        close(actual[key], saved[key])
    for (budget, method, metric), data in per.items():
        saved_risk = report["risks"][budget][method][metric]
        mse = {name: np.mean(x) for name, x in data.items()}
        assert len(mse) == 7 and all(len(x) == 4 for x in data.values())
        for name, v in mse.items():
            close(np.sqrt(v), saved_risk["by_unit"][name])
        close(np.sqrt(np.mean(list(mse.values()))), saved_risk["rmse"])
    receipt = dict(passed=True, participants=7, fitted_cells_per_donor=4, folds=28,
                   real_fit_access_probes=4, reconstructed_predictions=280, checked_mse_rows=len(saved),
                   checked_donor_macro_metrics=len(per), scored_gene_range=[min(coverage), max(coverage)],
                   unsupported_interaction_fraction_range=[min(outside.values()), max(outside.values())],
                   scope="Three observed recovery means determine two affine secants. Off-span retention is unconstrained. Fold errors and genes are correlated within seven participants.")
    (out/"verification.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--panel", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True, help="Existing unseen_branch.py result directory")
    main(**vars(args.parse_args()))
