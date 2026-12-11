"""Retest a late population-level RNA update with no day-92 fitting labels."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from stage_flow import load_inputs, mse


def run(by_time, genes, samples, out):
    out.mkdir(parents=True, exist_ok=True)
    scores = []
    replay = 0.0
    for i, j, k in product(range(3), repeat=3):
        train0 = np.delete(by_time[0], i, axis=0)
        train21 = np.delete(by_time[21], j, axis=0)
        panel = np.argsort(-np.concatenate([train0, train21]).mean(0), kind="stable")[:2048]
        mu0 = train0[:, panel].mean(0)
        mu21 = train21[:, panel].mean(0)
        d = mu21-mu0
        unit = d/np.linalg.norm(d)
        day57 = by_time[57][:, panel]
        cut = day57[k]
        late = np.delete(day57, k, axis=0).mean(0)
        true = by_time[92][:, panel]
        target_change = true.mean(0)-cut
        q = float(np.clip((late-mu0) @ d/(d @ d), 1e-3, 1.0))
        component = ((cut-mu0) @ unit)*unit
        flow = cut + (q**(35/36)-1)*component
        full_flow = mu0 + q**(35/36)*(cut-mu0)
        half = q**(17.5/36)
        replay = max(replay, float(np.max(np.abs((mu0+half*(mu0+half*(cut-mu0)-mu0))-full_flow))))
        apparent_velocity = (late-mu21)/36
        estimates = {"hold_cut": cut, "early_baseline": mu0, "late_rank1_flow": flow,
                     "late_full_flow": full_flow, "late_full_direct": cut + 35*apparent_velocity,
                     "late_rank1_direct": cut+35*(apparent_velocity @ unit)*unit}
        row = {"early_hold": [i, j], "late_hold": k, "observed_q": q, "models": {}}
        for name, prediction in estimates.items():
            change = prediction-cut
            row["models"][name] = {"day92_endpoint_mse": mse(true, prediction),
                                   "late_change_mse": mse(target_change, change),
                                   "direction_projection_mse": float(np.mean(((true-prediction) @ unit)**2))}
        scores.append(row)
        np.savez_compressed(out/f"fold_{i}_{j}_{k}.npz", genes=genes[panel], cut=cut,
                            day92=true, **estimates)
    assert replay < 1e-10
    means = {}
    for name, fields in scores[0]["models"].items():
        means[name] = {key.replace("_mse", "_rmse"): float(np.sqrt(np.mean([
            row["models"][name][key] for row in scores
        ]))) for key in fields}
    result = {"samples": samples, "aggregate": means, "n_folds": len(scores),
              "fitted_q_range": [min(s["observed_q"] for s in scores), max(s["observed_q"] for s in scores)],
              "composition_replay_error": replay, "folds": scores}
    (out/"scores.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("soft", "archive", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(*load_inputs(args.soft, args.archive), args.out)
