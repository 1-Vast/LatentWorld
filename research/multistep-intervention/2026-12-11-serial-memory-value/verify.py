"""Independently re-score threshold and allocation losses from saved predictions."""
import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def independently_integrated(y, q, limit):
    def surplus(x):
        lo = np.clip(x,0,limit)
        return x*lo-lo**2/2
    return (surplus(y)-surplus(q)-np.clip(q,0,limit)*(y-q))/limit


def run(parent):
    fit = load(parent/"runs/primary/scores.json")
    result = load(parent/"runs/transport/transport_scores.json")
    train = fit["train_rows"]
    ar = [x["actual"] for x in train if x["actual"]<0]
    c = np.quantile(-np.array(ar),.9)
    assert c == fit["threshold_ceiling"]
    checks = 0
    for m in train:
        for v in ("mode","linear","feedback"):
            np.testing.assert_array_equal(m["features"][v+"_full"],m["features"][v+"_last"])
            checks+=1
    originals = load(parent/"runs/primary/predictions.json")
    extra = load(parent/"runs/transport/transport_predictions.json")
    risk_checks = []
    for plate in ("GH1915","GH2003","GH1950"):
        group = extra if plate == "GH1950" else [x for x in originals if x["plate"]==plate]
        for target in group[0]["actual"]:
            truth = -np.array([x["actual"][target] for x in group])
            for model in group[0]["predictions"][0] if plate!="GH1950" else group[0]["forecast_by_well"][0]:
                phat = -np.stack([x["forecasts"][model] for x in group])
                from_rows = -np.stack([np.mean([r[model] for r in x["predictions"] if model in r],axis=0)
                                   if plate!="GH1950" else np.mean([r[model] for r in x["forecast_by_well"]],axis=0)
                                   for x in group])
                np.testing.assert_allclose(from_rows,phat,atol=1e-12,rtol=0)
                analytic = independently_integrated(truth,phat,c).mean()
                source = result["transport"][target] if plate=="GH1950" else fit["by_plate"][plate][target]
                risk_checks.append(abs(analytic-source[model]["regret_integrated"]))
    allocation_checks = 0
    for p, tables in result["allocation"].items():
        for a in tables.values():
            actual=a["actual_deep_minus_early"]
            for b in a["models"].values():
                q=b["action"]
                loss = abs(actual) / 4 if q is None else (abs(actual)/2 if q != int(actual>0) else 0.)
                risk_checks.append(abs(loss-b["regret_per_cohort"]))
                allocation_checks += 1
    max_error = max(risk_checks)
    assert max_error < 1e-12
    return dict(identical_shallow_history_designs=checks,score_comparisons=len(risk_checks),
                allocation_comparisons=allocation_checks,largest_discrepancy=max_error)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    q=p.parse_args()
    print(json.dumps(run(q.root),indent=2))
