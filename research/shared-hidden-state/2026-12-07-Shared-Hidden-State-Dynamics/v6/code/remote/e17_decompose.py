"""E17: decompose per-window excess risk into correction energy vs alignment.

Pure re-analysis of archived v5 runs. No training, no data modification, no new splits.

For the common reference B (per-schedule training weighted mean of the label) and any
predictor p, with c = p - B and r = y - B, the per-window masked MSE satisfies exactly

    err(p) - err(B) = <c,c> - 2 <c,r>          energy E = <c,c>,  alignment A = <c,r>

The archived `*_alignment` field is derived by inverting this identity
(natural_gpu_rankfix.py:232), so re-deriving it proves nothing. This script instead
recomputes E and A from predictions.npz (S1), then evaluates the consequences:

  S2  rho = A/E distribution                        (amplitude vs direction)
  S3  best per-window scalar rescaling:  Delta* = -A^2/E   (amplitude upper bound)
  S4  oracle pick among all archived (arm, name) pairs     (selection upper bound)
  S5  can energy alone tell whether a correction helps?    (AUC; label-free feasibility)

Usage:
  python e17_decompose.py --out /root/autodl-tmp/lw_v6_20261208/runs/e17
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

NATURAL = Path("/root/autodl-tmp/lw_state_007/20261208/natural")
RUNS = ("inherit", "pca_rankfix")
TARGET_KEY = {"absolute": "measured", "disjoint_delta": "displacement"}
# predictors that never see the held-out mid-state: usable at prediction time
OBS_FREE = {"rollout", "predicted", "no_first_update", "direct_ridge"}
# predictors that consume the measured mid-state (observation-informed)
OBS_USING = {"observed", "hard_update", "half_update"}
EPS = 1e-15


def sha256_of(path: Path, chunk: int = 1 << 25) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def group_weights(pairs):
    """probe.weights verbatim: 1/(pair multiplicity * distinct trajectories within culture)."""
    rows = [tuple(p) for p in pairs]
    sizes = Counter(rows)
    trajectories = Counter(culture for culture, _ in sizes)
    return np.array([1.0 / (sizes[p] * trajectories[p[0]]) for p in rows])


def wm(a, b, mask):
    """mask-weighted per-row mean of a*b (probe.mean_losses generalised)."""
    return np.sum(np.where(mask, a * b, 0.0), axis=1) / np.maximum(mask.sum(1), 1)


def auc(score, label):
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=bool)
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    ordered = score[order]
    start = 0
    for i in range(1, len(ordered) + 1):
        if i == len(ordered) or ordered[i] != ordered[start]:
            if i - start > 1:
                ranks[order[start:i]] = (start + 1 + i) / 2.0
            start = i
    return float((ranks[label].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def analyse_run(run: str, natural: Path, report: dict, lines: list) -> None:
    run_dir = natural / run
    records = [json.loads(line) for line in
               (run_dir / "per_edge.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    pair_by_edge = {}
    for rec in records:
        pair = (rec["culture"], rec["trajectory"])
        assert pair_by_edge.get(rec["edge"], pair) == pair, f"{run}: inconsistent pair per edge"
        pair_by_edge[rec["edge"]] = pair
    archived = {}
    for rec in records:
        key = (rec["seed"], round(float(rec["fraction"]), 6), rec["transition"], rec["task"])
        archived.setdefault(key, {})[rec["edge"]] = rec

    for path in (run_dir / "per_edge.jsonl", run_dir / "predictions.npz"):
        report["assets"].append({"path": str(path), "bytes": path.stat().st_size,
                                 "sha256": sha256_of(path)})

    with np.load(run_dir / "predictions.npz", allow_pickle=False) as archive:
        edge_to_row = {int(e): i for i, e in enumerate(archive["edge"])}
        held = [edge_to_row[e] for e in pair_by_edge]
        edges = list(pair_by_edge)
        mask = archive["observe"][held]
        weight = group_weights([pair_by_edge[e] for e in edges])
        weight = weight / weight.sum()

        cells = defaultdict(list)
        for key in archive.files:
            parts = key.split("/")
            if len(parts) == 5 and parts[3] in TARGET_KEY and parts[4] != "common":
                cells[(parts[0], parts[1], parts[2], parts[3])].append(parts[4])

        rows, oracle_stack, oracle_base = [], defaultdict(list), {}
        identity = {"energy": 0.0, "alignment": 0.0, "identity": 0.0, "n": 0}
        for (seed, fraction, arm, task), names in sorted(cells.items()):
            base = f"{seed}/{fraction}/{arm}/{task}"
            common = archive[f"{base}/common"][held]
            target = archive[TARGET_KEY[task]][held]
            err_common = wm(common - target, common - target, mask)
            predictors = {}
            for name in sorted(names):
                pred = archive[f"{base}/{name}"][held]
                correction = pred - common
                residual = target - common
                err = wm(pred - target, pred - target, mask)
                energy = wm(correction, correction, mask)
                alignment = wm(correction, residual, mask)
                predictors[name] = err
                identity["identity"] = max(identity["identity"],
                                           float(np.max(np.abs((err - err_common)
                                                               - (energy - 2 * alignment)))))
                rec = archived.get((int(seed), round(float(fraction), 6), arm, task))
                if name in ("observed", "predicted", "rollout") and rec:
                    ae = np.array([rec[e][f"{name}_energy"] for e in edges])
                    aa = np.array([rec[e][f"{name}_alignment"] for e in edges])
                    identity["energy"] = max(identity["energy"],
                                             float(np.max(np.abs(energy - ae))))
                    identity["alignment"] = max(identity["alignment"],
                                                float(np.max(np.abs(alignment - aa))))
                    identity["n"] += 1
                rho = np.divide(alignment, energy, out=np.full_like(energy, np.nan),
                                where=energy > EPS)
                scalar_bound = -np.divide(alignment ** 2, energy,
                                          out=np.zeros_like(energy), where=energy > EPS)
                helps = err < err_common
                row = dict(run=run, seed=int(seed), fraction=float(fraction), arm=arm, name=name,
                           task=task, n_windows=len(edges),
                           err_common=float(weight @ err_common), err=float(weight @ err),
                           excess=float(weight @ (err - err_common)),
                           energy=float(weight @ energy), alignment=float(weight @ alignment),
                           rho_median=float(np.nanmedian(rho)), rho_mean=float(np.nanmean(rho)),
                           share_helps=float(helps.mean()),
                           share_helps_weighted=float(weight @ helps),
                           share_nonpositive_alignment=float((alignment <= 0).mean()),
                           scalar_gain_abs=float(weight @ scalar_bound),
                           scalar_gain_relative=float((weight @ scalar_bound)
                                                      / (weight @ err_common)),
                           # attainable with one global scalar fitted on the same windows
                           global_scalar_gain_relative=float(((weight @ alignment) ** 2)
                                                             / (weight @ energy)
                                                             / (weight @ err_common)),
                           auc_energy_helps=auc(energy, helps))
                rows.append(row)
                for i, edge in enumerate(edges):
                    lines.append(dict(run=run, seed=int(seed), fraction=float(fraction), arm=arm,
                                      name=name, task=task, edge=edge,
                                      err_common=float(err_common[i]), err=float(err[i]),
                                      energy=float(energy[i]), alignment=float(alignment[i]),
                                      weight=float(weight[i])))
            oracle_stack[(seed, fraction, task)].append(
                (dict(predictors), {k: v for k, v in predictors.items() if k in OBS_FREE}))
            oracle_base[(seed, fraction, task)] = err_common

        oracle = {}
        for (seed, fraction, task), stack in oracle_stack.items():
            base = oracle_base[(seed, fraction, task)]
            entry = dict(seed=int(seed), common=float(weight @ base))
            for tag, values in (("all", [v for allp, _ in stack for v in allp.values()]),
                                ("obs_free", [v for _, freep in stack for v in freep.values()])):
                best = np.stack(values).min(axis=0)
                entry[f"oracle_{tag}"] = float(weight @ best)
                entry[f"gain_{tag}"] = (entry["common"] - entry[f"oracle_{tag}"]) / entry["common"]
                entry[f"n_predictors_{tag}"] = len(values)
            oracle.setdefault(str(fraction), {}).setdefault(task, []).append(entry)
        report["runs"][run] = dict(cells=rows, n_edges=len(records), n_windows=len(edges),
                                   identity=identity, oracle=oracle)
    print(f"[{run}] cells={len(rows)} windows={len(edges)} "
          f"identity_E={identity['energy']:.2e} identity_A={identity['alignment']:.2e}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--natural", type=Path, default=NATURAL)
    args = parser.parse_args()
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)

    report = {"schema": 1, "experiment": "E17", "generated_utc": "",
              "assets": [], "runs": {}, "flags": {}}
    lines: list[dict] = []
    for run in RUNS:
        analyse_run(run, args.natural, report, lines)

    model_names = OBS_FREE | OBS_USING
    rows = [row for run in report["runs"].values() for row in run["cells"]]
    model_rows = [r for r in rows if r["name"] in model_names]
    identity = {run: report["runs"][run]["identity"] for run in RUNS}
    tol = 1e-6
    ok = all(v["energy"] <= tol and v["alignment"] <= tol and v["identity"] <= tol
             for v in identity.values())
    def by_class(rows, names):
        return [r for r in rows if r["name"] in names]

    free_rows, using_rows = by_class(model_rows, OBS_FREE), by_class(model_rows, OBS_USING)
    gains_free = [e["gain_obs_free"] for run in report["runs"].values()
                  for frac in run["oracle"].values() for items in frac.values() for e in items]
    gains_all = [e["gain_all"] for run in report["runs"].values()
                 for frac in run["oracle"].values() for items in frac.values() for e in items]
    # improvement is the NEGATIVE of the risk change; scalar_gain_relative <= 0 always
    rho_med = float(np.median([r["rho_median"] for r in free_rows]))
    scalar_med = float(np.median([-r["scalar_gain_relative"] for r in free_rows]))
    scalar_best = float(np.max([-r["scalar_gain_relative"] for r in free_rows]))
    global_med = float(np.median([r["global_scalar_gain_relative"] for r in free_rows]))
    aucs = [r["auc_energy_helps"] for r in free_rows if r["auc_energy_helps"] is not None]
    auc_med = float(np.median(aucs)) if aucs else None
    oracle_med = float(np.median(gains_free)) if gains_free else None
    report["flags"] = dict(
        S1_identity_ok=bool(ok),
        S2_rho_median=rho_med,
        S2_verdict=("energy_dominated" if rho_med <= 0.25 else
                    "mixed" if rho_med < 1.0 else "alignment_dominated"),
        S3_scalar_gain_median=scalar_med, S3_scalar_gain_best=scalar_best,
        S3_scalar_improvement_oracle_median=scalar_med,
        S3_scalar_improvement_oracle_max=scalar_best,
        S3_scalar_improvement_global_median=global_med,
        S3_verdict=("amplitude_fix_cannot_help" if scalar_med < 0.01 else
                    "limited_room" if scalar_med < 0.10 else "amplitude_is_substantive"),
        S4_oracle_gain_median_obs_free=oracle_med,
        S4_oracle_gain_median_all=float(np.median(gains_all)) if gains_all else None,
        S4_verdict=("not_a_selection_problem"
                    if (oracle_med is not None and oracle_med < 0.01)
                    else "selection_room_exists" if oracle_med is not None else "undefined"),
        S5_auc_median=auc_med,
        S5_verdict=("energy_uninformative" if (auc_med is not None and 0.45 <= auc_med <= 0.55)
                    else "energy_carries_signal" if auc_med is not None else "undefined"),
        share_helps_median_obs_free=float(np.median([r["share_helps"] for r in free_rows])),
        share_helps_median_obs_using=float(np.median([r["share_helps"] for r in using_rows])),
        share_nonpositive_alignment_median_obs_free=float(
            np.median([r["share_nonpositive_alignment"] for r in free_rows])),
        rho_median_obs_using=float(np.median([r["rho_median"] for r in using_rows]))
        if using_rows else None,
        n_cells_obs_free=len(free_rows), n_cells_obs_using=len(using_rows),
    )
    report["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["elapsed_seconds"] = time.monotonic() - started
    (args.out / "e17_report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.out / "e17_per_window.jsonl").open("w", encoding="utf-8") as stream:
        stream.writelines(json.dumps(line) + "\n" for line in lines)
    print(json.dumps(report["flags"], indent=2), flush=True)
    print(f"elapsed {report['elapsed_seconds']:.1f}s windows_lines={len(lines)}", flush=True)


if __name__ == "__main__":
    main()
