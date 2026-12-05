"""Exclude complete matched raw physical traces from both files before external attribution."""
import json
from pathlib import Path

import numpy as np

from audit import load_raw
from composition import CALIBRATION


def decision(rows, predictions, measured):
    costs, hits = [], []
    for pair in rows:
        for j in range(3):
            y = measured[pair, j]
            z = predictions[pair, j]
            if not np.isfinite(y + z).all():
                continue
            win = z <= z.min() + 1e-10
            cost = y - y.min()
            hits.append(float(np.mean(cost[win] < 1e-10)))
            costs.append(float(np.mean(cost[win])))
    return dict(n=len(costs), hits=sum(hits), regret=np.mean(costs) if costs else None)


def run():
    folder = Path("authors/Validation/_Excel")
    observed = {k:load_raw(folder/(k+"_master_fluorescence_results.xlsx"))[:,1:4] for k in CALIBRATION}
    traces = {k:{tuple(z.ravel()) for z in v.reshape(-1,3,9)} for k,v in observed.items()}
    arrays = np.load("memory-predictions.npz")
    endpoints = np.load("predictions.npz")
    report = {}
    for key, v in observed.items():
        others = set.union(*(t for k,t in traces.items() if k!=key))
        blocked = [j for j in range(26) if any(tuple(z.ravel()) in others for z in v[j].reshape(-1,3,9))]
        def keep(pairs):
            return [p for p in pairs if not set(blocked).intersection(p)]
        pairs = keep([[i,i+3] for i in [8,9,10,20,21,22]])
        menus = keep([[8,9,10],[14,17],[15,18],[16,19]])
        y = endpoints[key+".counts"].sum(-1)
        g = np.log(y[-1]/y[0])
        area = endpoints[key+".area"]
        a = np.log(area[-1]/area[0])
        results = {}
        for entry in arrays.files:
            line, mode = entry.split(".")
            if line!=key:
                continue
            pred = np.log(arrays[entry].sum(2))
            accepted = [j for j in range(8,26) if j not in blocked]
            results[mode] = dict(order=decision(pairs,pred,g),same_first=decision(menus,pred,g),
                         area_order=decision(pairs,pred,a),area_same_first=decision(menus,pred,a),
                         endpoint_RMSE=np.sqrt(np.nanmean((pred[accepted]-np.log(y[-1,accepted]))**2)))
        report[key] = dict(excluded_one_based=[i+1 for i in blocked],methods=results)
    Path("unique-scores.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    run()
