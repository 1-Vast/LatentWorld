"""Evaluate next-passage clone detection with an initial-RNA-only entry cohort."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from pdx_holiday_flow import READOUTS, apply, build_fit, checkpoint, features, patient_weights, rows, state


HERE = Path(__file__).resolve().parent


def examples(patients):
    for name, patient in patients.items():
        for cut, panel in patient["panels"].items():
            start, mid, *later = [patient["bags"][key] for key in panel["keys"]]
            for clone, bag in start["clones"].items():
                if bag["all"]["n"] < 5:
                    continue
                m = mid["clones"].get(clone, {})
                future_count = np.array([end["clones"].get(clone, {}).get("all", {}).get("n", 0)
                                         for end in later])
                yield name, cut, clone, bag["all"], m.get("update"), future_count, start["population"]["all"]["n"]


def design(example, maps, model):
    _, _, _, source, observed, _, total = example
    initial = state(source)
    fraction = np.log(source["n"] / total)
    if model == "abundance":
        return np.array([[fraction], [fraction]])
    if model == "direct":
        return np.stack([np.r_[fraction, features(initial)]] * 2)
    if model == "updated_direct":
        return np.stack([np.r_[fraction, features(initial), features(state(observed))]] * 2)
    stochastic = model != "deterministic"
    if model == "updated" and observed is not None:
        shared = checkpoint(state(observed))
    else:
        shared = checkpoint(apply(maps["T"], initial, stochastic))
    suffix = ["pooled"] * 2 if model == "no_action" else READOUTS
    return np.stack([np.r_[fraction, features(apply(maps[a], shared, stochastic))] for a in suffix])


def logistic(x, y, w):
    center = w @ x
    scale = np.maximum(np.sqrt(w @ (x - center) ** 2), .1)
    z = np.column_stack([np.ones(len(x)), (x - center) / scale])
    penalty = np.r_[0., np.full(x.shape[1], .25)]
    prior = float(np.clip(w @ y, .005, .995))
    if np.all(y == y[0]):
        return lambda xt: np.full(len(xt), prior)

    def objective(coef):
        eta = z @ coef
        error = expit(eta) - y
        loss = w @ (np.logaddexp(0, eta) - eta * y) + .5 * np.sum(penalty * coef ** 2)
        grad = z.T @ (w * error) + penalty * coef
        return loss, grad

    start = np.r_[np.log(prior / (1 - prior)), np.zeros(x.shape[1])]
    fit = minimize(objective, start, jac=True, method="BFGS", options={"gtol": 1e-8})
    if np.linalg.norm(fit.jac) > 1e-6:
        raise RuntimeError(f"Logistic fit did not converge: {fit.message}")

    def predict(xt):
        return expit(fit.x[0] + ((xt - center) / scale) @ fit.x[1:])

    return predict


def evaluate(data):
    patients = data["patients"]
    candidates = list(examples(patients))
    clone_panels = list(rows(patients, "clone"))
    modes = ("abundance", "direct", "deterministic", "stochastic", "no_action", "updated", "updated_direct")
    results = {}
    for held in patients:
        fit_rows = [r for r in clone_panels if r[0] != held]
        train = [r for r in candidates if r[0] != held]
        test = [r for r in candidates if r[0] == held]
        maps = build_fit(fit_rows)[0]
        y_train = np.stack([r[-2] for r in train]) >= 5
        y_test = np.stack([r[-2] for r in test]) >= 5
        split_labels = np.array([r[1] for r in test])
        has_update = np.array([r[4] is not None for r in test])
        out = {}
        for mode in modes:
            is_update = mode.startswith("updated")
            train_mask = np.array([r[4] is not None or not is_update for r in train])
            test_mask = has_update if is_update else np.ones(len(test), dtype=bool)
            xt = np.stack([design(r, maps, mode) for r, ok in zip(train, train_mask) if ok])
            xv = np.stack([design(r, maps, mode) for r, ok in zip(test, test_mask) if ok])
            w = patient_weights([r[0] for r, ok in zip(train, train_mask) if ok])
            train_outcomes = y_train[train_mask]
            if mode == "no_action":
                # Share the head as well so the predicted contrast is exactly zero.
                classifier = logistic(xt[:, 0, :], train_outcomes.mean(1), w)
                pred = np.stack([classifier(xv[:, a, :]) for a in range(2)], axis=1)
            else:
                pred = np.stack([logistic(xt[:, a, :], train_outcomes[:, a], w)(xv[:, a, :])
                                 for a in range(2)], axis=1)
            residual = pred - y_test[test_mask]
            contrast_residual = residual[:, 0] - residual[:, 1]
            out[mode] = {}
            strata = {"available_cut": has_update[test_mask]}
            if not is_update:
                strata["all_open"] = test_mask
            for cohort, included in strata.items():
                panel_tags = split_labels[test_mask]
                panels = {}
                for tag in sorted(set(panel_tags[included])):
                    selected = (panel_tags == tag) & included
                    panels[tag] = {"brier": float(np.mean(residual[selected] ** 2)),
                                   "branch_mse": float(np.mean(contrast_residual[selected] ** 2))}
                out[mode][cohort] = {"by_panel": panels, **{
                    m: float(np.mean([v[m] for v in panels.values()])) for m in ("brier", "branch_mse")}}
        results[held] = {"candidates": len(test),
                         "cut_available": sum(row[4] is not None for row in test),
                         "discordant": int(np.count_nonzero(y_test[:, 0] != y_test[:, 1])),
                         "modes": out}
    macro = {
        cohort: {mode: {m: float(np.mean([r["modes"][mode][cohort][m] for r in results.values()]))
                        for m in ("brier", "branch_mse")}
                 for mode in modes if all(cohort in r["modes"][mode] for r in results.values())}
        for cohort in ("all_open", "available_cut")}
    return {"scope": "at least five clone-assigned RNA cells at the assayed endpoint",
            "baseline_requirement": "initial clone has at least five RNA cells",
            "patients": results, "macro": macro}


if __name__ == "__main__":
    data = json.loads((HERE / "pdx_holiday_rna_bags.json").read_text())
    report = evaluate(data)
    (HERE / "pdx_holiday_fate_scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"macro": report["macro"], "counts": {
        key: [v["candidates"], v["cut_available"], v["discordant"]]
        for key, v in report["patients"].items()}}, indent=2))
