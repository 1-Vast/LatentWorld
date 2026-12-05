"""Separate the identifiability of an order effect from choosing a calibration assay."""
from itertools import product
import json
from pathlib import Path

import numpy as np

from composition import CALIBRATION, schedules


def terminal(growth, path, reflected):
    size = len(path)
    val = np.zeros_like(growth[0, 0])
    for j, action in enumerate(path):
        t = size - 1 - j if reflected else j
        val += growth[t+1,action] - growth[t,action]
    return val


def contrast(arm, counts):
    return np.log((counts * np.exp(arm[0])).sum(-1)) - np.log((counts * np.exp(arm[1])).sum(-1))


def run():
    f = np.load("predictions.npz")
    unique = json.loads(Path("unique-scores.json").read_text())
    report, archive = {}, {}
    schedules_all = schedules()
    for name in CALIBRATION:
        counts = f[name+".counts"]
        fixed = counts[::2,:8]
        n0 = fixed[0].mean(axis=0)
        response = np.log(fixed / fixed[0])
        observed = np.log(counts[-1]/counts[0])
        truth = np.log(counts[-1].sum(-1)/counts[0].sum(-1))
        chrono = np.stack([terminal(response,s,False) for s in schedules_all])
        lag = np.stack([terminal(response,s,True) for s in schedules_all])
        reverse = np.stack([terminal(response,s[::-1],False) for s in schedules_all])
        equal = float(abs(lag-reverse).max())
        constant_fit = float(abs(chrono[:8] - response[-1]).max())
        assert max(equal,constant_fit) < 1e-10
        cal = np.array([21, 24])
        raw_cal = observed[cal,1]
        ccal, lcal = chrono[cal,1], lag[cal,1]
        base_diff = ccal[0]-ccal[1]
        obs_diff = raw_cal[0]-raw_cal[1]
        change = lcal[0]-lcal[1]-base_diff
        weight = float(np.clip(np.dot(change,obs_diff-base_diff)/max(change@change,1e-15),0,1))
        banned = set(i-1 for i in unique[name]["excluded_one_based"])
        rows = [i for i in (8,10,20,22) if not banned.intersection([i,i+3])]
        # Same two multi-channel calibration wells feed each comparison method.
        costs, deltas, targets = {}, {}, []
        signs = []
        for i, mix in product(rows, [0,2]):
            pair = [i,i+3]
            c, l = chrono[pair,mix], lag[pair,mix]
            target = truth[i,mix]-truth[i+3,mix]
            if not (np.isfinite(target) and np.isfinite(c+l).all()):
                continue
            targets.append(target)
            get = lambda est: contrast(est,n0[mix])
            estimates = {
                "chronological direct":get(c), "exposure history":get(l),
                "calibrated time allocation":get((1-weight)*c+weight*l),
                "carry ranking":truth[cal[0],1]-truth[cal[1],1],
                "carry subgroup responses":get(raw_cal),
                "calibrate direct residuals":get(c+raw_cal-ccal),
                "calibrate history residuals":get(l+raw_cal-lcal),
            }
            assert abs(estimates["chronological direct"]+estimates["exposure history"]) < 1e-9
            signs.append(int(np.sign(target)))
            for k, est in estimates.items():
                chosen = .5 if abs(est)<1e-10 else float(est>0)
                regret = max(target,0)*(1-chosen)+max(-target,0)*chosen
                costs.setdefault(k,[]).append(regret)
                deltas.setdefault(k,[]).append(est)
        report[name] = dict(calibration_weight=weight,n=len(signs),positive=sum(j>0 for j in signs),
                    maximum_identity_error=equal,maximum_continuous_curve_error=constant_fit,
                    averages={k:{"regret":np.mean(v),"delta_RMSE":np.sqrt(np.mean((np.array(targets)-deltas[k])**2))}
                              for k,v in costs.items()})
        archive[name+".truth"] = targets
        for k,ds in deltas.items():
            archive[name+"."+k] = ds
    np.savez_compressed("calibration-predictions.npz",**archive)
    Path("calibration.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    run()
