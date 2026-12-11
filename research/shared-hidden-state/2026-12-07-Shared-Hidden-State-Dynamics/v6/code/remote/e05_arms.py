"""E05: matched arms B0-B7 on the frozen split.  (rev 2, after independent review)

Frozen criteria: PROTOCOL_BRANCH.md section 5.  B4 may claim a transfer
contribution only if it beats B0 (common reference), B1 (unshrunk persistence),
B2 (shared map, no residualisation) and B7 (direct future model given the SAME
information), and only if destroying the individual offset (B6) removes the
gain.

rev 2 changes forced by review (each was a fabricated-null or tautology bug):
  * every map arm now receives the schedule one-hot; without it B2/B7 could not
    know the horizon or the condition that B4 gets for free through B.
  * B7 now runs on (start state, schedule) -> e and adds B back: same inputs and
    same labels as B4, instead of predicting raw y from z alone.
  * B3's residual map is now actually applied to held-out rows (before it was
    identically B0 there).
  * B6c is now a real cohort offset around a global centre (before it was
    identically zero, because r_t is centred within each schedule cell).
  * B5 rivals re-solve their own scalar on the projected direction instead of
    reusing the rank-1 lambda.
  * added: schedule-coverage assert, E04 regression asserts, alignment cosine,
    fit-only grouped CV for every alpha, separate RNG streams matching E04.

Deliberately unchanged: features are fitted UNWEIGHTED (as in E04) so that B0,
B1 and B4 reproduce E04's frozen numbers exactly.  That asymmetry biases every
rival slightly AGAINST B4; it is recorded as a limit, not silently fixed.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

DIGEST = "334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17"
E04_REF_MSE = 11.474814559368156
E04_LAMBDA = 0.208
E04_B1_GAIN = -0.3971329517837377
E04_B4_ENERGY = 0.4555204881012525


def weights_for(rows):
    pairs = [(r["group_id"], r["trajectory_id"]) for r in rows]
    sizes = Counter(pairs)
    traj = Counter(g for g, _ in sizes)
    w = np.array([1.0 / (sizes[p] * traj[p[0]]) for p in pairs])
    return w / w.sum()


def fit_predict(Xtr, Ytr, Xte, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0).clip(min=1e-6)
    Z = (Xtr - mu) / sd
    W = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (Ytr - Ytr.mean(0)))
    return ((Xte - mu) / sd) @ W + Ytr.mean(0)


def grouped_cv_alpha(X, Y, groups, grid=(1.0, 10.0, 100.0, 1000.0)):
    best, best_err = grid[0], np.inf
    for a in grid:
        err, used = 0.0, False
        for g in np.unique(groups):
            hold = groups == g
            if (~hold).sum() < 5 or hold.sum() < 1:
                continue
            used = True
            pred = fit_predict(X[~hold], Y[~hold], X[hold], a)
            err += float(np.mean(np.sum((pred - Y[hold]) ** 2, axis=1)))
        if used and err < best_err:
            best, best_err = a, err
    return best


def wls_scalar(r, e, w, fit):
    """Weighted least-squares scalar on fit rows only, clipped at zero."""
    num = float(np.sum(r[fit] * e[fit], axis=1) @ w[fit])
    den = float(w[fit] @ np.sum(r[fit] ** 2, axis=1)) + 1e-12
    return max(num / den, 0.0)


def sse(pred, y, w):
    return float(w @ np.sum((pred - y) ** 2, axis=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--components", type=int, default=32)
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sys.path[:0] = [str(args.prior / "code"), str(args.state / "code")]
    import probe
    from matched_rollout import strict_rows

    ev = args.prior / "evidence"
    mp = ev / "split_manifest.json"
    assert probe.digest(mp) == DIGEST
    manifest, _, _, clouds, _ = probe.load(mp, True)
    lookup = {r["edge_index"]: r for r in manifest["edges"]}
    prev = {(r["role"], r["trajectory_id"], r["target_id"]): r for r in lookup.values()}
    with np.load(ev / "development-final/predictions.npz") as dev, \
         np.load(ev / "historical-7/predictions.npz") as hist:
        take = strict_rows(dev, hist)
        rows = [lookup[int(hist["edge"][i])] for i in take]
    first = [prev[r["role"], r["trajectory_id"], r["source_id"]] for r in rows]
    ids = [[r["source_id"] for r in first], [r["target_id"] for r in rows]]
    fit = np.array([r["role"] == "fit" for r in rows])
    sel = ~fit
    groups = np.array([r["group_id"] for r in rows])
    sched = [(probe.time_key(i), probe.time_key(j)) for i, j in zip(first, rows)]
    uniq = sorted(set(k for k, f in zip(sched, fit) if f))
    sidx = np.array([uniq.index(k) if k in uniq else -1 for k in sched])

    missing = int(((sidx < 0) & sel).sum())
    assert missing == 0, f"{missing} held-out windows have no fit-side schedule cell"
    assert (sidx >= 0).all(), "a fit row has no schedule cell (impossible by construction)"

    w = weights_for(rows)
    x_t = np.stack([clouds[p].mean(0, dtype=float) for p in ids[0]])
    y = np.stack([clouds[p].mean(0, dtype=float) for p in ids[1]])
    S = np.eye(len(uniq))[sidx]

    B = np.zeros_like(y)
    b_t = np.zeros_like(y)
    for k in range(len(uniq)):
        ctrl = fit & (sidx == k)
        if ctrl.sum() == 0:
            continue
        wk = w[ctrl][:, None]
        B[sidx == k] = (wk * y[ctrl]).sum(0) / wk.sum()
        b_t[sidx == k] = (wk * x_t[ctrl]).sum(0) / wk.sum()
    e = y - B
    r_t = x_t - b_t

    mu0 = x_t[fit].mean(0)
    _, _, Vt = np.linalg.svd(x_t[fit] - mu0, full_matrices=False)
    P = Vt[:args.components].T
    Zt = (x_t - mu0) @ P
    Rd = r_t @ P

    arms = {}
    arms["B0 common evolution"] = B.copy()
    arms["B1 persistence (unshrunk)"] = B + r_t

    XS = np.c_[x_t, S]
    a2 = grouped_cv_alpha(XS[fit], y[fit], groups[fit])
    b2 = B.copy()
    b2[sel] = fit_predict(XS[fit], y[fit], XS[sel], a2)
    arms["B2 shared map, no residualisation"] = b2

    RS = np.c_[Rd, S]
    a3 = grouped_cv_alpha(RS[fit], e[fit], groups[fit])
    d3 = np.zeros_like(y)
    d3[sel] = fit_predict(RS[fit], e[fit], RS[sel], a3)
    arms["B3 common ref + residual map"] = B + d3

    lam = wls_scalar(r_t, e, w, fit)
    assert abs(lam - E04_LAMBDA) < 5e-3, f"lambda {lam} does not reproduce E04"

    arms["B4 shrunk static offset"] = B + lam * r_t

    def projected(dirT, name):
        pr = r_t @ dirT
        lp = wls_scalar(pr, e, w, fit)
        arms[name] = B + lp * (pr @ dirT.T)
        return lp

    _, _, Vr = np.linalg.svd(r_t[fit], full_matrices=False)
    lam_pca = projected(Vr[:args.rank].T, "B5 equal-rank PCA projection")
    Qm = np.linalg.qr(np.random.default_rng(12345).standard_normal((r_t.shape[1], args.rank)))[0]
    lam_rnd = projected(Qm, "B5 equal-rank random directions")

    rng = np.random.default_rng(11)
    r_perm = r_t.copy()
    for k in range(len(uniq)):
        idx = np.flatnonzero((sidx == k) & sel)
        if len(idx) > 1:
            r_perm[idx] = r_t[rng.permutation(idx)]
        elif len(idx) == 1:
            other = np.flatnonzero((sidx == k) & fit)
            if len(other):
                r_perm[idx] = r_t[rng.choice(other)]
    arms["B6a miscoded individual offset"] = B + lam * r_perm
    arms["B6b zero offset"] = B.copy()

    g0 = (w[fit][:, None] * x_t[fit]).sum(0) / w[fit].sum()
    r_cohort = np.zeros_like(r_t)
    for k in range(len(uniq)):
        ctrl = fit & (sidx == k)
        if ctrl.sum():
            r_cohort[sidx == k] = (w[ctrl][:, None] * (x_t[ctrl] - g0)).sum(0) / w[ctrl].sum()
    assert np.abs(r_cohort[sel]).max() > 1e-6, "cohort offset degenerated to zero"
    arms["B6c cohort-level offset (not individual)"] = B + lam * r_cohort

    ZS = np.c_[Zt, S]
    a7 = grouped_cv_alpha(ZS[fit], e[fit], groups[fit])
    b7 = B.copy()
    b7[sel] = B[sel] + fit_predict(ZS[fit], e[fit], ZS[sel], a7)
    arms["B7 direct future model (same info)"] = b7

    ww = w[sel]
    y_sel = y[sel]
    B_sel = B[sel]
    e_sel = e[sel]
    base = sse(B_sel, y_sel, ww)
    assert abs(base - E04_REF_MSE) < 1e-6, f"common reference {base} != E04"

    b1_gain = (base - sse(arms["B1 persistence (unshrunk)"][sel], y_sel, ww)) / base
    assert abs(b1_gain - E04_B1_GAIN) < 1e-9, f"B1 gain {b1_gain} != E04"

    report = {
        "rows": int(len(rows)), "fit": int(fit.sum()), "evaluated": int(sel.sum()),
        "heldout_groups": int(len(np.unique(groups[sel]))),
        "heldout_rows_without_schedule": missing,
        "schedule_cells": int(len(uniq)),
        "lambda_fit_only": lam, "lambda_pca": lam_pca, "lambda_random": lam_rnd,
        "alphas": {"B2": a2, "B3": a3, "B7": a7},
        "rank": args.rank, "components": args.components,
        "mse_common_reference": base,
        "mse_is_weighted_sum_not_mean": True,
        "coordinate": "raw gene mean (log1p source space); weighted sum of squared errors over genes",
        "rival_fitting": "unweighted (as in E04); biases rivals against B4 - recorded as a limit",
        "identity_residual_note": "algebraic wiring check only; identically zero by construction",
        "arms": {},
    }

    e_energy = sse(e_sel, np.zeros_like(e_sel), ww)
    for name, pred in arms.items():
        p_sel = pred[sel]
        d = p_sel - B_sel
        l = sse(p_sel, y_sel, ww)
        energy = sse(d, np.zeros_like(d), ww)
        cross = float(ww @ np.sum(e_sel * d, axis=1))
        cos = cross / (np.sqrt(energy) * np.sqrt(e_energy) + 1e-12)
        if name == "B4 shrunk static offset":
            assert abs(energy - E04_B4_ENERGY) < 1e-9, f"B4 energy {energy} != E04"
        report["arms"][name] = {
            "mse": l, "gain_vs_B0": (base - l) / base,
            "energy": energy, "cross": cross, "alignment_cos": float(cos),
            "identity_residual": abs(l - (base + energy - 2 * cross)),
        }

    report["b6b_identical_to_B0"] = bool(np.array_equal(arms["B6b zero offset"], arms["B0 common evolution"]))

    pairs = [
        ("B4 shrunk static offset", "B0 common evolution"),
        ("B4 shrunk static offset", "B1 persistence (unshrunk)"),
        ("B4 shrunk static offset", "B2 shared map, no residualisation"),
        ("B4 shrunk static offset", "B3 common ref + residual map"),
        ("B4 shrunk static offset", "B5 equal-rank PCA projection"),
        ("B4 shrunk static offset", "B5 equal-rank random directions"),
        ("B4 shrunk static offset", "B6a miscoded individual offset"),
        ("B4 shrunk static offset", "B6c cohort-level offset (not individual)"),
        ("B4 shrunk static offset", "B7 direct future model (same info)"),
    ]
    blocks = [np.flatnonzero(groups[sel] == g) for g in np.unique(groups[sel])]
    rng_b = np.random.default_rng(20261208)
    draws = [np.concatenate([blocks[i] for i in rng_b.integers(0, len(blocks), len(blocks))])
             for _ in range(1000)]
    sq = {name: np.sum((pred[sel] - y_sel) ** 2, axis=1) for name, pred in arms.items()}
    boot = {}
    for a, b in pairs:
        vals = []
        for ii in draws:
            wq = ww[ii]
            vals.append(float((wq @ (sq[b][ii] - sq[a][ii])) / (wq @ sq[b][ii])))
        arr = np.array(vals)
        boot[f"{a} minus {b}"] = {
            "p50": float(np.percentile(arr, 50)),
            "p05": float(np.percentile(arr, 5)),
            "p95": float(np.percentile(arr, 95)),
            "frac_positive": float(np.mean(arr > 0)),
        }
    report["paired_bootstrap_over_groups"] = boot
    report["bootstrap_unit"] = "group_id (culture); pairs are the same windows for both arms"
    (args.out / "e05_report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")

    print(f"rows={report['rows']} fit={report['fit']} eval={report['evaluated']} "
          f"groups={report['heldout_groups']} cells={report['schedule_cells']}")
    print(f"lambda={lam:.4f} pca={lam_pca:.4f} rnd={lam_rnd:.4f} alphas={report['alphas']}")
    print(f"ref MSE={base:.6f}")
    print(f"{'arm':44s}{'MSE':>11s}{'vs B0':>10s}{'energy':>10s}{'cos':>8s}")
    for name, v in report["arms"].items():
        print(f"{name:44s}{v['mse']:11.4f}{100*v['gain_vs_B0']:+9.2f}%"
              f"{v['energy']:10.4f}{v['alignment_cos']:+8.3f}")
    for name, v in boot.items():
        print(f"boot {name:58s} p50 {100*v['p50']:+6.2f}% "
              f"[{100*v['p05']:+6.2f},{100*v['p95']:+6.2f}] pos {v['frac_positive']:.2f}")


if __name__ == "__main__":
    main()
