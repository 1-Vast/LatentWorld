"""E04 layer 2: is there a learnable correction direction with positive alignment?

v5 found the production correction had energy 0.0302 but alignment -0.0027: right
size, wrong direction.  This asks the prior question -- can ANY correction
learned from the start state line up with the true residual on held-out windows?

All candidates d are evaluated with the exact identity
    L(B + d) - L(B) = ||d||^2 - 2<e, d>,   e = Y - B
so a candidate wins only if 2<e,d> > ||d||^2.  Alignment is reported separately
because a large ||d||^2 with negative alignment is the v5 failure mode.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

DIGEST = "334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17"


def weights_for(rows):
    pairs = [(r["group_id"], r["trajectory_id"]) for r in rows]
    sizes = Counter(pairs)
    traj = Counter(g for g, _ in sizes)
    w = np.array([1.0 / (sizes[p] * traj[p[0]]) for p in pairs])
    return w / w.sum()


def fit_predict(Xtr, Ytr, Xte, alpha):
    """Least-squares on the fit windows, applied to unseen windows."""
    mu, sd = Xtr.mean(0), Xtr.std(0).clip(min=1e-6)
    Z = (Xtr - mu) / sd
    W = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (Ytr - Ytr.mean(0)))
    return ((Xte - mu) / sd) @ W + Ytr.mean(0)


def ridge(X, Y, alpha, groups, cross_fit=True):
    """Return out-of-fold predictions on `groups`; if not cross_fit, return in-fold."""
    pred = np.zeros_like(Y)
    uniq = np.unique(groups)
    if not cross_fit or len(uniq) < 3:
        mu, sd = X.mean(0), X.std(0).clip(min=1e-6)
        Z = (X - mu) / sd
        W = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (Y - Y.mean(0)))
        return Z @ W + Y.mean(0), True
    for g in uniq:
        hold = groups == g
        if hold.sum() < 1 or (~hold).sum() < 5:
            pred[hold] = Y[~hold].mean(0) if (~hold).sum() else 0.0
            continue
        mu, sd = X[~hold].mean(0), X[~hold].std(0).clip(min=1e-6)
        Z = (X[~hold] - mu) / sd
        W = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (Y[~hold] - Y[~hold].mean(0)))
        pred[hold] = ((X[hold] - mu) / sd) @ W + Y[~hold].mean(0)
    return pred, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--components", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=10.0)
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
    ids = [[r["source_id"] for r in first], [r["source_id"] for r in rows],
           [r["target_id"] for r in rows]]
    fit = np.array([r["role"] == "fit" for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    sched = [(probe.time_key(i), probe.time_key(j)) for i, j in zip(first, rows)]
    uniq = sorted(set(k for k, f in zip(sched, fit) if f))
    sidx = np.array([uniq.index(k) if k in uniq else -1 for k in sched])
    w = weights_for(rows)

    x_t = np.stack([clouds[p].mean(0, dtype=float) for p in ids[0]])
    y = np.stack([clouds[p].mean(0, dtype=float) for p in ids[2]])
    mid = np.stack([clouds[p].mean(0, dtype=float) for p in ids[1]])

    # per-schedule training reference for both start and end
    B = np.zeros_like(y)
    b_t = np.zeros_like(y)
    for k in range(len(uniq)):
        sel = fit & (sidx == k)
        if sel.sum() == 0:
            continue
        wk = w[sel][:, None]
        B[sidx == k] = (wk * y[sel]).sum(0) / wk.sum()
        b_t[sidx == k] = (wk * x_t[sel]).sum(0) / wk.sum()
    e = y - B                      # true residual against the common reference
    r_t = x_t - b_t                # start deviation (the only legal individual info)

    # PCA on training starts
    mu0 = x_t[fit].mean(0)
    _, _, Vt = np.linalg.svd(x_t[fit] - mu0, full_matrices=False)
    P = Vt[:args.components].T
    Zt = (x_t - mu0) @ P
    Rd = r_t @ P

    cands = {
        "d=0 (common ref)": np.zeros_like(y),
        "persistence r_t": r_t,
    }
    # trained on fit windows only, applied to every window (held-out included)
    pr = np.zeros_like(y)
    pr[~fit] = fit_predict(Rd[fit], e[fit], Rd[~fit], args.alpha)
    pr[fit] = ridge(Rd[fit], e[fit], args.alpha, groups[fit])[0]
    cands["pred r_t (ridge)"] = pr
    pz = np.zeros_like(y)
    pz[~fit] = fit_predict(Zt[fit], e[fit], Zt[~fit], args.alpha)
    pz[fit] = ridge(Zt[fit], e[fit], args.alpha, groups[fit])[0]
    cands["pred Z_t (ridge)"] = pz
    sched_feat = np.eye(len(uniq))[np.clip(sidx, 0, len(uniq) - 1)]
    ps = np.zeros_like(y)
    ps[~fit] = fit_predict(sched_feat[fit], e[fit], sched_feat[~fit], 1e-6)
    cands["pred schedule-only"] = ps
    # amplitude-only fix of persistence: the best non-negative scalar on the fit windows
    dtr = r_t[fit]
    scale = float((np.sum(dtr * e[fit], axis=1) @ w[fit]) / (w[fit] @ np.sum(dtr ** 2, axis=1) + 1e-12))
    cands["persistence, fit-side optimal scale"] = r_t * max(scale, 0.0)
    rng0 = np.random.default_rng(11)
    r_perm = r_t.copy()
    for k in range(len(uniq)):
        selk = np.flatnonzero((sidx == k) & (~fit))
        if len(selk) > 1:
            r_perm[selk] = r_t[rng0.permutation(selk)]
        elif len(selk) == 1:
            other = np.flatnonzero((sidx == k) & fit)
            if len(other):
                r_perm[selk] = r_t[rng0.choice(other)]
    # the decisive decomposition: is the CHANGE in deviation predictable at all?
    dr_true = e - r_t
    pred_dr = np.zeros_like(y)
    pred_dr[~fit] = fit_predict(Zt[fit], dr_true[fit], Zt[~fit], args.alpha)
    pred_dr[fit] = ridge(Zt[fit], dr_true[fit], args.alpha, groups[fit])[0]
    cands["pred deviation CHANGE (ridge on Z_t)"] = pred_dr
    cands["static offset + predicted CHANGE"] = r_t * max(scale, 0.0) + pred_dr
    cands["PLACEBO persistence (other window's r_t)"] = r_perm * max(scale, 0.0)
    pr_perm = np.zeros_like(y)
    pr_perm[~fit] = fit_predict(Rd[fit], e[fit], Rd[rng0.permutation(np.flatnonzero(~fit))], args.alpha)
    pr_perm[fit] = ridge(Rd[fit], e[fit], args.alpha, groups[fit])[0]
    cands["PLACEBO ridge on shuffled r_t"] = pr_perm

    sel = ~fit
    ww = w[sel]
    out = {"rows": int(len(rows)), "fit": int(fit.sum()), "evaluated": int(sel.sum()),
           "groups_heldout": int(len(np.unique(groups[sel]))), "alpha": args.alpha,
           "components": args.components,
           "coordinate": "raw gene mean (log1p source space), unweighted MSE over genes",
           "candidates": {}}
    base = float(ww @ (np.sum((B[sel] - y[sel]) ** 2, axis=1)))
    print(f"persistence optimal fit-side scale = {scale:.3f}")
    for name, d in cands.items():
        ds = d[sel]
        l2 = float(ww @ np.sum(ds ** 2, axis=1))
        cross = float(ww @ np.sum(e[sel] * ds, axis=1))
        loss = base + l2 - 2 * cross
        cos = cross / (np.sqrt(l2) * np.sqrt(float(ww @ np.sum(e[sel] ** 2, axis=1))) + 1e-12)
        out["candidates"][name] = {
            "mse": loss, "mse_ref": base, "gain": (base - loss) / base,
            "energy": l2, "cross": cross, "alignment_cos": cos,
            "identity_residual": abs(loss - (base + l2 - 2 * cross)),
        }
    # cluster bootstrap over held-out groups for the two learned candidates
    uniq_h = np.unique(groups[sel])
    blocks = [np.flatnonzero(groups[sel] == g) for g in uniq_h]
    rng = np.random.default_rng(20261208)
    boot = {}
    for name in ("static offset + predicted CHANGE", "pred deviation CHANGE (ridge on Z_t)", "pred r_t (ridge)", "persistence r_t",
                 "persistence, fit-side optimal scale", "PLACEBO persistence (other window's r_t)"):
        ds = cands[name][sel]
        l2 = np.sum(ds ** 2, axis=1)
        cr = np.sum(e[sel] * ds, axis=1)
        b0 = np.sum((B[sel] - y[sel]) ** 2, axis=1)
        vals = []
        for _ in range(1000):
            pick = rng.integers(0, len(uniq_h), len(uniq_h))
            ii = np.concatenate([blocks[i] for i in pick])
            wq = ww[ii]
            vals.append(float((wq @ (2 * cr[ii] - l2[ii])) / (wq @ b0[ii])))
        boot[name] = {"gain_p05": float(np.percentile(vals, 5)),
                      "gain_p50": float(np.percentile(vals, 50)),
                      "gain_p95": float(np.percentile(vals, 95)),
                      "frac_positive": float(np.mean(np.array(vals) > 0))}
    out["bootstrap_over_heldout_groups"] = boot
    (args.out / "e04_report.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"rows={out['rows']} fit={out['fit']} eval={out['evaluated']} heldout_groups={out['groups_heldout']}")
    print(f"ref MSE={base:.4f}")
    print(f"{'candidate':34s} {'gain':>8s} {'energy':>10s} {'cross':>10s} {'cos':>7s}")
    for name, v in out["candidates"].items():
        print(f"{name:34s} {100*v['gain']:+7.2f}% {v['energy']:10.4f} {v['cross']:10.4f} {v['alignment_cos']:+7.3f}")
    for name, v in boot.items():
        print(f"boot {name:40s} p50 {100*v['gain_p50']:+6.2f}% [{100*v['gain_p05']:+6.2f},{100*v['gain_p95']:+6.2f}] pos {v['frac_positive']:.2f}")


if __name__ == "__main__":
    main()
