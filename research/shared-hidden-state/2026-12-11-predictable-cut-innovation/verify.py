"""Independently replay fixed dynamics and scores from saved EKAR cut states."""

import json
from pathlib import Path
import sys

import numpy as np


def fit_action_metrics(path):
    report = json.loads((path / "scores.json").read_text(encoding="utf-8"))["results"]
    tol = 1e-10
    max_error = 0.0
    verification = {}

    def check(computed, expected):
        nonlocal max_error
        gap = float(np.max(np.abs(computed - expected), initial=0.0))
        max_error = max(max_error, gap)
        assert gap <= tol, gap

    for name, receipt in report.items():
        with np.load(path / (name + ".npz"), allow_pickle=False) as f:
            h = receipt["lead"]["3"]
            well, arm, group, weight = (f[k] for k in ("well", "arm", "group", "weights"))
            outcome = f["truth"][:, [1, 3, 7]] - f["raw"][:, [22]]
            state, anchor, ca, cb = (f[k] for k in ("base", "start", "observed_a", "observed_b"))
            t = np.arange(1, 9)
            cut = f["lead3_dense_state"]
            e = cut - state
            raw = f["raw"][:, :20]
            lead = "lead3_dense_0_"
            forecast = (raw - f[lead + "mean"]) / f[lead + "sd"] @ f[lead + "coef"] + f[lead + "bias"]
            check(cut, state + forecast)
            check(f["lead3_observed_state"], state + (ca + cb) / 2)
            check(f["lead3_observed_half_a_state"], state + ca)
            check(f["lead3_observed_half_b_state"], state + cb)
            check(f["lead3_dense_branch_axis_state"] + f["lead3_dense_branch_normal_state"], state + cut)
            check(f["lead3_observed_residual_axis_state"] + f["lead3_observed_residual_normal_state"],
                  cut + f["lead3_observed_state"])
            check(weight @ ((ca - e) * (cb - e)).mean(1), h["dense_paired_cut_error"])
            horizon_checks = 0
            for key in ("open", "dense", "observed", "swap_dense", "swap_residual"):
                z = f["lead3_" + key + "_state"]
                after = []
                for a in (0, 1):
                    mu, rate = f["mu"][a], f["k"][a]
                    a_step = np.exp(-rate)
                    values = [z]
                    for _ in t:
                        values.append(values[-1] * a_step + mu * (1 - a_step))
                    after.append(np.stack(values[1:], axis=1))
                    horizon_checks += len(t)
                yr = np.stack(after, axis=1)
                delta = f["scale"] * (yr - z[:, None, None]).sum(3)
                absolute = f["raw"][:, 2, None, None] + f["scale"] * (yr - anchor[:, None, None]).sum(3)
                check(delta, f[f"lead3_{key}_delta"])
                check(absolute, f[f"lead3_{key}_level"])
                obs = delta[np.arange(len(arm)), arm][:, [1, 3, 7]]
                check(np.sqrt((weight[:, None] * (obs - outcome)**2).sum(0)),
                      np.array(h[key]["change"]["factual"]))
                error = []
                for g in receipt["strata"]:
                    cells = []
                    for a in (0, 1):
                        bins = [np.flatnonzero((well == q) & (arm == a) & (group == g)) for q in np.unique(well)]
                        cells.append([ii for ii in bins if len(ii) >= 12])
                    lift = delta[:, 1] - delta[:, 0]
                    factual_0, factual_1 = [np.mean([outcome[ii].mean(0) for ii in blocks], 0) for blocks in cells]
                    est_0, est_1 = [np.mean([lift[ii][:, [1, 3, 7]].mean(0) for ii in blocks], 0)
                                    for blocks in cells]
                    error.append(factual_1 - factual_0 - (est_0 + est_1) / 2)
                check(np.sqrt(np.square(error).mean(0)), np.array(h[key]["change"]["branch"]))
            check(np.array(h["dense"]["change"]["branch"]), np.array(h["swap_dense"]["change"]["branch"]))
            check(np.array(h["observed"]["change"]["branch"]), np.array(h["swap_residual"]["change"]["branch"]))
            verification[name] = {"cells": len(arm), "shared_rollout_checks": horizon_checks}
    for hold in (1, 2, 3):
        with np.load(path / f"dose10_held{hold}.npz") as source, np.load(path / f"dose1_held{hold}.npz") as target:
            keys = [k for k in source.files if k.startswith("lead") and k.endswith("_coef")]
            assert keys
            for key in keys:
                np.testing.assert_array_equal(source[key], target[key])
    return dict(verification=verification, max_absolute_error=max_error)


if __name__ == "__main__":
    print(json.dumps(fit_action_metrics(Path(sys.argv[1])), indent=2))
