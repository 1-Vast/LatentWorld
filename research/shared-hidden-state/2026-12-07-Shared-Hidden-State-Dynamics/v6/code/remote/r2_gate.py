"""R2: is the E17 energy signal usable as a label-free gate?

Rule (PROTOCOL_R2.md): per window, use pred iff ||pred - B||^2 is below the rho-quantile
of energies, else fall back to the common reference B.  rho is a quantile of energies, so
neither rho nor tau touches a label.

Two nulls, both with the same retention count:
  N1 uniform random retention
  N2 difficulty-matched: stratify by per-window err_common into deciles, sample within
     decile  -> rules out "the gate is just picking easy windows".

Usage:
  python r2_gate.py --out /root/autodl-tmp/lw_v6_20261208/runs/r2
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

NATURAL = Path("/root/autodl-tmp/lw_state_007/20261208/natural")
RUNS = ("inherit", "pca_rankfix")
TARGET_KEY = {"absolute": "measured", "disjoint_delta": "displacement"}
OBS_FREE = {"rollout", "predicted", "no_first_update", "direct_ridge"}
RHOS = [round(0.1 * i, 1) for i in range(1, 10)]
B = 500
RNG = np.random.default_rng(20261208)


def group_weights(pairs):
    rows = [tuple(p) for p in pairs]
    sizes = Counter(rows)
    trajectories = Counter(culture for culture, _ in sizes)
    return np.array([1.0 / (sizes[p] * trajectories[p[0]]) for p in rows])


def wm(a, b, mask):
    return np.sum(np.where(mask, a * b, 0.0), axis=1) / np.maximum(mask.sum(1), 1)


def spearman(x, y):
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else None


def uniform_masks(k, n, b):
    m = np.zeros((b, n), dtype=bool)
    order = np.argsort(RNG.random((b, n)), axis=1)
    np.put_along_axis(m, order[:, :k], True, axis=1)
    return m


def matched_masks(need_by_stratum, strata, n, b):
    """Same per-stratum counts as the gate, random within stratum (difficulty-matched)."""
    m = np.zeros((b, n), dtype=bool)
    draw = RNG.random((b, n))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        need = min(int(round(need_by_stratum[s])), len(idx))
        if need <= 0:
            continue
        rank = np.argsort(np.argsort(draw[:, idx], axis=1), axis=1)
        m[:, idx] = rank < need
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report = {"cells": [], "primary": {}, "assets": [], "elapsed_s": None}

    for run in RUNS:
        run_dir = NATURAL / run
        records = [json.loads(L) for L in
                   (run_dir / "per_edge.jsonl").read_text(encoding="utf-8").splitlines() if L.strip()]
        pair_by_edge = {}
        for rec in records:
            pair_by_edge[rec["edge"]] = (rec["culture"], rec["trajectory"])
        report["assets"].append(str(run_dir / "predictions.npz"))

        with np.load(run_dir / "predictions.npz", allow_pickle=False) as archive:
            edge_to_row = {int(e): i for i, e in enumerate(archive["edge"])}
            edges = list(pair_by_edge)
            held = [edge_to_row[e] for e in edges]
            mask = archive["observe"][held]
            weight = group_weights([pair_by_edge[e] for e in edges])
            weight = weight / weight.sum()
            cultures = np.array([pair_by_edge[e][0] for e in edges])

            cells = defaultdict(list)
            for key in archive.files:
                parts = key.split("/")
                if len(parts) == 5 and parts[3] in TARGET_KEY and parts[4] != "common":
                    cells[(parts[0], parts[1], parts[2], parts[3])].append(parts[4])

            for (seed, fraction, arm, task), names in sorted(cells.items()):
                base = f"{seed}/{fraction}/{arm}/{task}"
                common = archive[f"{base}/common"][held]
                target = archive[TARGET_KEY[task]][held]
                err_c = wm(common - target, common - target, mask)
                for name in sorted(names):
                    pred = archive[f"{base}/{name}"][held]
                    corr = pred - common
                    err = wm(pred - target, pred - target, mask)
                    energy = wm(corr, corr, mask)
                    n = len(edges)
                    order = np.argsort(energy)
                    ranks = np.empty(n, dtype=int)
                    ranks[order] = np.arange(n)
                    # deciles of difficulty for the matched null
                    strata = np.zeros(n, dtype=int)
                    d_order = np.argsort(err_c)
                    for k, chunk in enumerate(np.array_split(d_order, 10)):
                        strata[chunk] = k

                    curve = []
                    for rho in RHOS:
                        k = max(1, int(round(rho * n)))
                        gate = ranks < k
                        gated = np.where(gate, err, err_c)
                        gain = float(weight @ (err_c - gated)) / float(weight @ err_c)
                        v = weight * (err_c - err)
                        denom = float(weight @ err_c)
                        keep_by_stratum = np.array([np.sum(gate & (strata == s))
                                                    for s in range(10)], dtype=float)
                        n1 = (uniform_masks(k, n, B) @ v) / denom
                        n2 = (matched_masks(keep_by_stratum, strata, n, B) @ v) / denom
                        curve.append({
                            "rho": rho, "kept": int(gate.sum()),
                            "gain": gain,
                            "null_uniform_mean": float(n1.mean()),
                            "null_uniform_p95": float(np.percentile(n1, 95)),
                            "null_uniform_p99": float(np.percentile(n1, 99)),
                            "null_matched_mean": float(n2.mean()),
                            "null_matched_p95": float(np.percentile(n2, 95)),
                            "null_matched_p99": float(np.percentile(n2, 99)),
                            "beats_uniform99": bool(gain > np.percentile(n1, 99)),
                            "beats_matched99": bool(gain > np.percentile(n2, 99)),
                        })

                    best = max(curve, key=lambda c: c["gain"])
                    k = best["kept"]
                    gate = ranks < k
                    gated = np.where(gate, err, err_c)
                    denom = float(weight @ err_c)
                    boot = []
                    is_primary = (arm == "bptt" and name == "rollout"
                                  and task == "absolute")
                    if is_primary or best["beats_matched99"]:
                        uniq = np.unique(cultures)
                        blocks = [np.flatnonzero(cultures == c) for c in uniq]
                        delta = err_c - gated
                        for _ in range(1000):
                            pick = RNG.integers(0, len(uniq), size=len(uniq))
                            sel = np.concatenate([blocks[i] for i in pick])
                            w2 = weight[sel]
                            boot.append(float(w2 @ delta[sel]) / float(w2 @ err_c[sel]))
                    report["cells"].append({
                        "run": run, "seed": int(seed), "fraction": float(fraction),
                        "arm": arm, "name": name, "task": task, "n_windows": n,
                        "obs_free": name in OBS_FREE,
                        "spearman_energy_vs_err_common": spearman(energy, err_c),
                        "rho_energy_vs_helps": spearman(energy, (err < err_c).astype(float)),
                        "curve": curve,
                        "best_rho": best["rho"], "best_gain": best["gain"],
                        "best_boot_mean": float(np.mean(boot)) if boot else None,
                        "best_boot_p95": float(np.percentile(boot, 95)) if boot else None,
                        "best_boot_p05": float(np.percentile(boot, 5)) if boot else None,
                        "best_beats_uniform99": best["beats_uniform99"],
                        "best_beats_matched99": best["beats_matched99"],
                    })

    # primary aggregate: bptt/rollout/absolute
    prim = [c for c in report["cells"]
            if c["arm"] == "bptt" and c["name"] == "rollout" and c["task"] == "absolute"]
    if not prim:
        arms = sorted({c["arm"] for c in report["cells"]})
        report["primary"] = {"status": "arm_not_found", "arms_present": arms}
    else:
        gains = np.array([c["best_gain"] for c in prim])
        report["primary"] = {
            "n_cells": len(prim),
            "best_rho": [c["best_rho"] for c in prim],
            "best_gain_mean": float(gains.mean()),
            "best_gain_min": float(gains.min()),
            "best_gain_max": float(gains.max()),
            "all_beats_uniform99": bool(all(c["best_beats_uniform99"] for c in prim)),
            "all_beats_matched99": bool(all(c["best_beats_matched99"] for c in prim)),
            "n_beats_matched99": int(sum(c["best_beats_matched99"] for c in prim)),
            "n_cells_positive": int((gains > 0).sum()),
        }

    # secondary: which (arm,name) cells, if any, clear both nulls at their best rho
    wins = [c for c in report["cells"] if c["best_beats_matched99"]]
    report["cells_clearing_both_nulls"] = len(wins)
    report["cells_total"] = len(report["cells"])
    report["top_by_gain"] = sorted(
        [{"run": c["run"], "seed": c["seed"], "fraction": c["fraction"], "arm": c["arm"],
          "name": c["name"], "task": c["task"], "best_rho": c["best_rho"],
          "best_gain": c["best_gain"], "matched_p99": c["curve"][RHOS.index(c["best_rho"])]
          ["null_matched_p99"]} for c in report["cells"]],
        key=lambda d: -d["best_gain"])[:12]
    report["elapsed_s"] = round(time.time() - t0, 1)
    (args.out / "r2_report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["primary"], ensure_ascii=False, indent=2))
    print("cells", report["cells_total"], "clear both nulls", report["cells_clearing_both_nulls"],
          "elapsed", report["elapsed_s"])


if __name__ == "__main__":
    main()
