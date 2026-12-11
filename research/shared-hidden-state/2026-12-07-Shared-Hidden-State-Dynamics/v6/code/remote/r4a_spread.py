"""R4a: does within-population spread at t carry information about the future
population MEAN at t+h, beyond the mean at t?

Pre-test for R4 (distribution-closed state).  No training of the transition: a ridge
readout from the state to the future mean, on the frozen split, is enough to decide
whether augmenting the state with second moments can have any headroom at all.

States compared (all in the training-window PCA basis fitted on mean_t):
  A  z   = P^T (mean_t - mu)                      (the state the current model uses)
  B  z+s = P^T (mean_t - mu)  (+)  P^T spread_t   (spread = per-gene std over cells)

Targets:  y  = mean of the end cloud          (absolute)
          dy = mean(end) - mean(mid)          (disjoint-bag displacement)

Reference: B_ref = per-schedule training weighted mean of the target (the "common
reference" that v5 could not beat).  alpha is chosen by grouped CV by culture inside
the fit windows only.

Usage:
  python r4a_spread.py --prior <prior dir> --state <state dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

DIGEST = "334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17"


def group_weights(pairs):
    rows = [tuple(p) for p in pairs]
    sizes = Counter(rows)
    traj = Counter(c for c, _ in sizes)
    return np.array([1.0 / (sizes[p] * traj[p[0]]) for p in rows])


def ridge_fit(X, Y, alpha):
    mu, sd = X.mean(0), X.std(0).clip(min=1e-6)
    Z = (X - mu) / sd
    A = Z.T @ Z + alpha * np.eye(Z.shape[1])
    W = np.linalg.solve(A, Z.T @ (Y - Y.mean(0)))
    return mu, sd, W, Y.mean(0)


def ridge_pred(model, X):
    mu, sd, W, b = model
    return ((X - mu) / sd) @ W + b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--components", type=int, default=32)
    ap.add_argument("--permute", type=int, default=5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    sys.path[:0] = [str(args.prior / "code"), str(args.state / "code")]
    import probe
    from matched_rollout import strict_rows, row_groups

    evidence = args.prior / "evidence"
    manifest_path = evidence / "split_manifest.json"
    assert probe.digest(manifest_path) == DIGEST, "split digest mismatch"
    manifest, _, _, clouds, _ = probe.load(manifest_path, True)
    lookup = {r["edge_index"]: r for r in manifest["edges"]}
    prev = {(r["role"], r["trajectory_id"], r["target_id"]): r for r in lookup.values()}
    with np.load(evidence / "development-final/predictions.npz") as dev, \
         np.load(evidence / "historical-7/predictions.npz") as hist:
        take = strict_rows(dev, hist)
        rows = [lookup[int(hist["edge"][i])] for i in take]
    first = [prev[r["role"], r["trajectory_id"], r["source_id"]] for r in rows]
    ids = [[r["source_id"] for r in first], [r["source_id"] for r in rows],
           [r["target_id"] for r in rows]]
    fit = np.array([r["role"] == "fit" for r in rows])
    schedule_keys = [(probe.time_key(i), probe.time_key(j)) for i, j in zip(first, rows)]
    unique = sorted(set(k for k, use in zip(schedule_keys, fit) if use))
    schedule = np.array([[k == v for v in unique] for k in schedule_keys], dtype=float)
    weight = group_weights([(r["group_id"], r["trajectory_id"]) for r in rows])
    weight = weight / weight.sum()

    mean_t = np.stack([clouds[pid].mean(0, dtype=float) for pid in ids[0]])
    spread_t = np.stack([clouds[pid].std(0, dtype=float) for pid in ids[0]])
    mean_mid = np.stack([clouds[pid].mean(0, dtype=float) for pid in ids[1]])
    y = np.stack([clouds[pid].mean(0, dtype=float) for pid in ids[2]])
    dy = y - mean_mid

    # PCA basis on TRAINING mean vectors only
    base = mean_t[fit]
    mu0 = base.mean(0)
    _, _, Vt = np.linalg.svd(base - mu0, full_matrices=False)
    P = Vt[:args.components].T
    Z = (mean_t - mu0) @ P
    S = spread_t @ P
    features = {"A_mean": Z, "B_mean_plus_spread": np.concatenate([Z, S], axis=1)}

    out = {"assets": str(manifest_path), "digest": DIGEST, "n_rows": int(len(rows)),
           "n_fit": int(fit.sum()), "components": args.components, "targets": {}}

    for tname, Y in (("absolute", y), ("displacement", dy)):
        # common reference: per-schedule training weighted mean of the target
        ref = np.zeros_like(Y)
        for k in range(len(unique)):
            sel = fit & (schedule[:, k] > 0)
            if sel.sum() == 0:
                continue
            w = weight[sel]
            ref[schedule[:, k] > 0] = (w[:, None] * Y[sel]).sum(0) / w.sum()
        err_ref = np.sum((ref[~fit] - Y[~fit]) ** 2, axis=1)
        res = {}
        for fname, F in features.items():
            Xtr, Ytr = F[fit], Y[fit]
            cultures = np.array([r["group_id"] for r in rows])[fit]
            alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
            scores = {}
            for a in alphas:
                errs = []
                for c in np.unique(cultures):
                    hold = cultures == c
                    if hold.sum() < 2 or (~hold).sum() < 5:
                        continue
                    m = ridge_fit(Xtr[~hold], Ytr[~hold], a)
                    errs.append(np.mean(np.sum((ridge_pred(m, Xtr[hold]) - Ytr[hold]) ** 2, 1)))
                scores[a] = float(np.mean(errs)) if errs else np.inf
            best_alpha = min(scores, key=scores.get)
            model = ridge_fit(Xtr, Ytr, best_alpha)
            pred = np.empty_like(Y)
            pred[~fit] = ridge_pred(model, F[~fit])
            err = np.sum((pred[~fit] - Y[~fit]) ** 2, axis=1)
            w = weight[~fit]
            res[fname] = {
                "alpha": best_alpha, "cv_scores": scores,
                "mse": float(w @ err / w.sum()),
                "mse_ref": float(w @ err_ref / w.sum()),
                "gain_vs_ref": float((w @ err_ref - w @ err) / (w @ err_ref)),
                "per_window_err": err.tolist(),
            }
        a_err = np.array(res["A_mean"]["per_window_err"])
        b_err = np.array(res["B_mean_plus_spread"]["per_window_err"])
        w = weight[~fit]
        rel = float((w @ (a_err - b_err)) / (w @ a_err))
        # paired bootstrap over cultures for the B-vs-A difference
        cult = np.array([r["group_id"] for r in rows])[~fit]
        uniq = np.unique(cult)
        blocks = [np.flatnonzero(cult == c) for c in uniq]
        rng = np.random.default_rng(20261208)
        boot = []
        for _ in range(1000):
            pick = rng.integers(0, len(uniq), size=len(uniq))
            sel = np.concatenate([blocks[i] for i in pick])
            ww = w[sel]
            boot.append(float(ww @ (a_err[sel] - b_err[sel]) / (ww @ a_err[sel])))
        res["B_vs_A_relative_improvement"] = rel
        res["B_vs_A_boot_p05"] = float(np.percentile(boot, 5))
        res["B_vs_A_boot_p95"] = float(np.percentile(boot, 95))
        res["B_vs_A_fraction_positive"] = float(np.mean(np.array(boot) > 0))
        for fname in ("A_mean", "B_mean_plus_spread"):
            res[fname].pop("per_window_err", None)
        out["targets"][tname] = res

    # null: same 64-dim capacity, but spread rows shuffled across windows (pairing destroyed)
    rng = np.random.default_rng(20261208)
    perm_panel = {}
    for perm_seed in range(args.permute):
        order = rng.permutation(len(rows))
        Fp = {"B": np.concatenate([Z, S[order]], axis=1)}
        for tname, Y in (("absolute", y), ("displacement", dy)):
            F = Fp["B"]
            Xtr, Ytr = F[fit], Y[fit]
            cultures = np.array([r["group_id"] for r in rows])[fit]
            best_a, best_s = None, np.inf
            for a in (0.1, 1.0, 10.0, 100.0, 1000.0):
                errs = []
                for c in np.unique(cultures):
                    hold = cultures == c
                    if hold.sum() < 2 or (~hold).sum() < 5:
                        continue
                    m = ridge_fit(Xtr[~hold], Ytr[~hold], a)
                    errs.append(np.mean(np.sum((ridge_pred(m, Xtr[hold]) - Ytr[hold]) ** 2, 1)))
                sc = float(np.mean(errs)) if errs else np.inf
                if sc < best_s:
                    best_a, best_s = a, sc
            model = ridge_fit(Xtr, Ytr, best_a)
            pred = ridge_pred(model, F[~fit])
            w = weight[~fit]
            perm_panel.setdefault(tname, []).append(
                float(w @ np.sum((pred - Y[~fit]) ** 2, axis=1) / w.sum()))
    for tname, vals in perm_panel.items():
        a_err = out["targets"][tname]["A_mean"]["mse"]
        out["targets"][tname]["permuted_spread_mse"] = float(np.mean(vals))
        out["targets"][tname]["permuted_spread_gain_vs_A"] = float((a_err - np.mean(vals)) / a_err)
    out["elapsed_s"] = round(time.time() - started, 1)
    (args.out / "r4a_report.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({t: {k: v for k, v in d.items() if k != "A_mean" and k != "B_mean_plus_spread"}
                      for t, d in out["targets"].items()}, ensure_ascii=False, indent=2))
    for t, d in out["targets"].items():
        for f in ("A_mean", "B_mean_plus_spread"):
            print(t, f, "mse=%.6f ref=%.6f gain=%+.4f alpha=%s"
                  % (d[f]["mse"], d[f]["mse_ref"], d[f]["gain_vs_ref"], d[f]["alpha"]))


if __name__ == "__main__":
    main()
