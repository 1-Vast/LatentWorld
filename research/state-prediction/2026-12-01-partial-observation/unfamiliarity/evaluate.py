"""Observed-input diagnostics for existing predictions. Python, NumPy, SciPy."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "2026-12-01-predictive-state"
sys.path.insert(0, str(PREVIOUS / "transfer"))
from run import adapt


def diagnostics(train, x):
    mean, scale = train.mean(0), np.maximum(train.std(0), 0.05)
    reference, query = (train - mean) / scale, (x - mean) / scale
    axes = np.linalg.svd(reference, full_matrices=False)[2][:4]
    residual = query - (query @ axes.T) @ axes
    nearest = np.sqrt(np.square(query[:, None] - reference).mean(-1).min(1))
    return np.sqrt(np.square(residual).mean(1)), nearest


def risks(sq, scores, units):
    rows = {}
    for unit in np.unique(units):
        idx = np.flatnonzero(units == unit)
        order = idx[np.argsort(scores[idx], kind="stable")]
        rows[str(unit)] = {}
        for count in (2, 4, 6):
            subsets = np.array(list(combinations(idx, count)))
            rows[str(unit)][count] = {
                "risk": float(np.sqrt(sq[order[:count]].mean())),
                "random": float(np.sqrt(sq[subsets].mean(1)).mean()),
            }
    macro = {k: {m: float(np.mean([v[k][m] for v in rows.values()]))
                 for m in ("risk", "random")} for k in (2, 4, 6)}
    return {"macro": macro, "experiments": rows}


def cuomo():
    data = np.load(PREVIOUS / "panel.npz")
    train = data["labels"] == "train"
    test = np.flatnonzero(data["labels"] == "test")
    units = data["unit"][test]
    observed = data["draws"].astype(float).mean(2)
    models = []
    for seed in (7, 17, 29):
        with np.load(PREVIOUS / f"predictions-{seed}.npz") as archive:
            np.testing.assert_array_equal(test, archive["test_panel_rows"])
            models.append([archive["probe_16_" + name].astype(float).mean(1)
                           for name in ("middle", "open", "restart")])
    estimates = np.asarray(models)
    middle, endpoint, restart = estimates.mean(0)
    disagreement = np.sqrt(estimates[:, 1].var(axis=0).mean(1))
    scores = {"ensemble_spread": disagreement}
    for name, stage, x in (("generated", 1, middle), ("measured", 1, observed[test, 1]),
                           ("initial", 0, observed[test, 0])):
        scores[name + "_pca"], scores[name + "_nearest"] = diagnostics(observed[train, stage], x)
    truth = data["means"][test, 2]
    sq = np.square(endpoint - truth).mean(1)
    restart_sq = np.square(restart - truth).mean(1)
    curves = {name: risks(restart_sq if name.startswith("measured") else sq, value, units)
              for name, value in scores.items()}
    reference = observed[train, 1]
    loo = [diagnostics(np.delete(reference, i, axis=0), reference[i:i+1])[0].item()
           for i in range(len(reference))]
    threshold = float(np.quantile(loo, 0.75))
    keep = scores["generated_pca"] <= threshold
    fallback = data["means"][train, 2].mean(0)
    fallback_sq = np.square(truth - fallback).mean(1)
    def average_risk(errors):
        return float(np.mean([np.sqrt(errors[units == u].mean()) for u in np.unique(units)]))
    rows = [{"panel_row": int(i), "unit": str(u), "endpoint_mse": float(err),
             "restart_mse": float(re), "fallback_mse": float(fb),
             **{key: float(x[j]) for key, x in scores.items()}}
            for j, (i, u, err, re, fb) in enumerate(zip(test, units, sq, restart_sq, fallback_sq))]
    return {"paired": {kind: {"generated_mean": float(scores["generated_"+kind].mean()),
                               "observed_mean": float(scores["measured_"+kind].mean()),
                               "generated_larger": int(np.sum(scores["generated_"+kind] > scores["measured_"+kind]))}
                       for kind in ("pca", "nearest")},
            "curves": curves, "fallback": {"training_loo_threshold": threshold,
            "accepted": int(keep.sum()), "units": len(test), "pure_open": average_risk(sq),
            "always_stage": average_risk(fallback_sq),
            "routed": average_risk(np.where(keep, sq, fallback_sq))}, "units": rows}


def drug_holdout():
    with np.load(PREVIOUS / "transfer/aggregate.npz") as data:
        x, y, dose, drug, repeat = (data[k] for k in ("source", "target", "dose", "drug", "repeat"))
        rows = []
        for held in np.unique(drug):
            for rep in np.unique(repeat):
                train = (drug != held) & (repeat != rep)
                test = (drug == held) & (repeat == rep)
                # Remove held-out outcomes before running the original fit.
                fit_y = np.where(train[:, None], y, 0.)
                pred = adapt(x, fit_y, dose, train, test, np.zeros((x.shape[1], x.shape[1])))[0]["reset"]
                err = np.sqrt(np.square(pred - (y[test] - x[test])).mean(1))
                pca, nearest = diagnostics(x[train], x[test])
                encoded = np.column_stack((x, np.log(dose)))
                joint = diagnostics(encoded[train], encoded[test])[1]
                for row, e, p, n, j in zip(np.flatnonzero(test), err, pca, nearest, joint):
                    rows.append(dict(row=int(row), drug=int(held), repeat=int(rep), rmse=float(e),
                                     pca=float(p), nearest=float(n), joint=float(j)))
    def corr(a, b):
        return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    scores = {}
    for name in ("pca", "nearest", "joint"):
        # Equal drug weight; average ties exactly, including identical plate controls.
        risks_by_drug = []
        for held in np.unique(drug):
            same = [row for row in rows if row["drug"] == held]
            score = np.array([r[name] for r in same])
            error = np.array([r["rmse"] for r in same])
            cutoff = np.sort(score)[len(same)//2-1]
            below, tied = score < cutoff, score == cutoff
            fraction = (len(same)//2 - below.sum()) / tied.sum()
            risks_by_drug.append({"drug": int(held), "score": float(score.mean()),
                                  "risk": float((error[below].sum()+fraction*error[tied].sum())/(len(same)//2)),
                                  "full": float(error.mean())})
        scores[name] = {"risk50": float(np.mean([r["risk"] for r in risks_by_drug])),
                        "random_or_full": float(np.mean([r["full"] for r in risks_by_drug])),
                        "between_drug_rank_r": corr([r["score"] for r in risks_by_drug],
                                                   [r["full"] for r in risks_by_drug]),
                        "by_drug": risks_by_drug}
    return {"new_drug_indicator_unique_values": [1], "scores": scores, "wells": rows}


if __name__ == "__main__":
    result = {"cuomo": cuomo(), "sciplex3": drug_holdout()}
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
