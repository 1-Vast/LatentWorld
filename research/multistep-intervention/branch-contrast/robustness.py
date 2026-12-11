"""Frozen sensitivity checks for panel overlap and dependence between drug pairs."""
import argparse
from pathlib import Path
import json

import numpy as np

from run import development, fit_step, forecast, metrics, subset, weights, save_json


def lines(data):
    # Contexts in the single-active archive are keyed by compound/line/dose/hours.
    return np.array([key.split("/")[1] for key in data["context"]])


def robustness(stage, results):
    splits = json.loads((results/"parents.json").read_bytes())
    frozen = json.loads((results/"freeze.json").read_bytes())
    data = development(stage)
    line = lines(data)
    out = {}
    large = {}
    train = np.isin(data["group"], splits["fit"])
    test = np.isin(data["group"], splits["test"])
    for held in sorted(set(line)):
        fit = subset(data, train & (line != held))
        query = subset(data, test & (line == held))
        w = weights(fit["group"])
        predictions = fit["raw"].astype(float)
        learned = []
        for name in frozen["selected"]:
            from run import step
            head = fit_step(name, fit, predictions, w)
            predictions = step(fit, predictions, head)
            learned.append(head)
        yhat = forecast(query, learned)
        rivals = {"selected":yhat, "zero":np.zeros_like(yhat), "historical":query["raw"],
                  "fit_mean":np.broadcast_to(w @ fit["truth"],query["truth"].shape)}
        out[held] = {"fit_rows":len(fit["group"]),"test_rows":len(query["group"]),
                     "fit_drugs":len(set(fit["group"])),"test_drugs":len(set(query["group"])),
                     "scores":{k:metrics(v,query)["rmse"] for k,v in rivals.items()}}
        large[held+"_truth"] = query["truth"]
        for k,v in rivals.items(): large[held+"_"+k] = v
        import pickle
        (results/f"omit-{held}-weights.pkl").write_bytes(pickle.dumps(learned,protocol=4))
    np.savez_compressed(results/"omit-line-predictions.npz",**large)
    comparisons = {}
    with np.load(results/"forecasts.npz",allow_pickle=False) as saved:
        for panel in ("test", "two_active"):
            y = saved[panel+"_truth"].astype(float)
            groups = saved[panel+"_group"]
            names = [k.removeprefix(panel+"_p_") for k in saved.files if k.startswith(panel+"_p_")]
            rmse = lambda name:np.sqrt(((saved[panel+"_p_"+name].astype(float)-y)**2).mean(1))
            parts = [set(str(val).split("/")) for val in groups]
            eligible = sorted(set().union(*parts))
            for rival in names:
                if rival=="selected" or rival.startswith("negated"):continue
                signed = rmse("selected")-rmse(rival)
                unique = sorted(set(groups))
                by = {g: float(signed[groups==g].mean()) for g in unique}
                errors = [v for v in by.values()]
                loo = [np.mean([v for g,v in by.items() if parent not in str(g).split("/")]) for parent in eligible]
                comparisons[panel+"_"+rival]=dict(selected_minus_other=float(np.mean(errors)),
                    improved_groups=sum(v<0 for v in errors),groups=len(errors),parents=len(eligible),
                    min_leave_one_parent=float(np.min(loo)),max_leave_one_parent=float(np.max(loo)))
    save_json(results/"robustness.json",dict(omitted_line=out,parent_deletion=comparisons))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",type=Path)
    parser.add_argument("results",type=Path)
    a=parser.parse_args()
    robustness(a.stage,a.results)

