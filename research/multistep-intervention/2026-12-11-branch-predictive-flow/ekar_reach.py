"""Optimistic lower bounds on errors reachable with the frozen EKAR rates and readout."""
import argparse
import json
from pathlib import Path

import numpy as np


def project_rows(truth, bias, jacobian):
    # Each row receives a freely chosen state fitted using its entire measured suffix.
    states = np.linalg.lstsq(jacobian, (truth-bias).T, rcond=None)[0].T
    return states@jacobian.T+bias


def results(weights, archive, day_report, method):
    k, mu = weights[method+"_k"], weights[method+"_mu"]
    scale = float(weights["scale"])
    age = np.arange(1,9)[:,None]
    phi = np.stack([-np.expm1(-age*rates) for rates in k]) * scale
    jac = -phi
    bias = np.einsum("ahi,ai->ah", phi, mu)
    b, a, well = [archive[n] for n in ("truth_delta","arm","well")]
    supported = []
    for arm in (0,1):
        cell = a == arm
        predicted = project_rows(b[cell],bias[arm],jac[arm])
        errors = np.mean((predicted-b[cell])**2, axis=1)
        supported.append(np.mean([np.mean(errors[well[cell]==v]) for v in np.unique(well[cell])]))
    factual = float(np.sqrt(np.mean(supported)))
    observed = np.asarray(day_report["observed_branch"])
    projected = project_rows(observed[None,:], bias[1]-bias[0], jac[1]-jac[0])[0]
    branch = float(np.mean((projected-observed)**2)**.5)
    actual = day_report["scores"][method+"_open"]
    if factual > actual["change_rmse"]+1e-8 or branch > actual["shared_branch_rmse"]+1e-8:
        raise ValueError("Optimistic projection exceeded its corresponding deployable error")
    state = archive[method+"_open_cut_z"]
    for arm in (0,1):
        np.testing.assert_allclose(state@jac[arm].T+bias[arm], archive[method+"_open_arm_delta"][:,arm],
                                   atol=2e-10, rtol=2e-10)
    return dict(factual_bound_rmse=factual, branch_bound_rmse=branch,
                factual_deployed_rmse=actual["change_rmse"], branch_deployed_rmse=actual["shared_branch_rmse"],
                factual_fraction_of_mse=(factual/actual["change_rmse"])**2,
                branch_fraction_of_mse=(branch/actual["shared_branch_rmse"])**2,
                branch_projection=projected.tolist(), branch_jacobian_rank=int(np.linalg.matrix_rank(jac[1]-jac[0])))


def main(run, out):
    summary = json.loads((run/"summary.json").read_text())
    report = {"fields": {}, "date_macro": {}, "scope":
        "Least-squares fit to measured futures, diagnostic only. Factual bound has one free cut state per actual cell and arm. Branch bound has a common population mean cut state and two factual arm means measured in different wells."}
    for dose, days in summary["test"].items():
        scores = {}
        for day, day_report in days.items():
            fold = run/f"held_{day}"
            with np.load(fold/"weights.npz",allow_pickle=False) as w, np.load(fold/(dose+"_predictions.npz"),allow_pickle=False) as p:
                models = ("plain","metric","response") if "response_E" in w.files else ("plain","metric")
                scores[day] = {m:results(w,p,day_report,m) for m in models}
        report["fields"][dose] = scores
        report["date_macro"][dose] = {m:{k:float(np.mean([d[m][k] for d in scores.values()]))
                                         for k in next(iter(scores.values()))[m] if k.endswith(("rmse","mse"))}
                                      for m in models}
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    main(args.run,args.out)
