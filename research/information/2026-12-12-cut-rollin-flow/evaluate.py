"""Whole-unit forecasts from one saved cut for acquired ERK and DLA snapshots."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from erk_probe import CUT, OUTCOME, START, encode, raw_panel
from fit import Route, fit
from landscape import DAYS, ROUTES, gate, get, samples
from replay import HELD, PRIMARY, histograms


def batches(origin, cut, target, first, second, early):
    records, open_records = [], []
    for x, c, y, a, b in zip(origin, cut, target, first, second):
        for t in (1, 2):
            weight = 1/(4*np.count_nonzero(second == b))
            records.append(Route(c, y[t-1], (b,)*t, weight))
            open_records.append(Route(x, y[t-1], (a,)*early+(b,)*t, weight))
    return records, open_records


def snapshot_steps(h, action, begin, end, weight):
    return [Route(z[t],z[t+1],(int(a),),weight/(len(h)*(end-begin)))
            for z,a in zip(h,action) for t in range(begin,end)]


def rounded_erk(data, bins, slope):
    return np.stack([encode(row,bins,slope)[1] for row in data])


def folds_erk(directory):
    source, other = [raw_panel(directory / f"dose{x}.npz") for x in (10,1)]
    for day in ("1","2","3"):
        train = [row for row in source if row["day"] != day]
        seen = np.concatenate([row["level"][:,CUT][np.isfinite(row["slope"][:,CUT])] for row in train])
        varied = np.concatenate([row["slope"][:,CUT] for row in train])
        bins = np.quantile(seen,[.25,.5,.75])
        slope = np.nanmedian(varied)
        h = rounded_erk(train,bins,slope)
        act = np.array([row["action"] for row in train])
        start_action = np.zeros(len(h),dtype=int)
        prefix = snapshot_steps(h,start_action,START,CUT,1.)
        observed, predicted = batches(h[:,START],h[:,CUT],h[:,CUT+1:CUT+3],start_action,act,2)
        tested = []
        for dose, data in ((10,source),(1,other)):
            test = [row for row in data if row["day"] == day]
            hist = rounded_erk(test,bins,slope)
            arms = np.stack([hist[np.array([r["action"] == a for r in test])].mean(0) for a in (0,1)])
            avg = arms.mean(0)
            tested.append(dict(tag=f"EGF{dose}", origin=avg[START], cut=avg[CUT],
                               arm_cuts=arms[:,CUT],
                               other=h[:,START].mean(0), first=0, early=2,
                               true=arms[:,CUT+1:], reader=OUTCOME, audit=(np.arange(8) % 2)[:,None]))
        yield "erk",day,8,prefix,observed,predicted,tested


def folds_dla(directory):
    data, _ = samples(directory)
    for day in DAYS:
        source = next(s for s in DAYS if s != day)
        h = histograms(data,np.concatenate(gate(data,source)))

        def at(date,t,r):
            return (get(h,date,t,r,"A") + get(h,date,t,r,"B"))/2

        for first in (0,1):
            held = (first,1-first)
            legal = [r for r in ROUTES if r != held]
            prefix = [Route(at(source,3,(a,a)),at(source,4,(a,a)),(a,),.5) for a in (0,1)]
            source_rows = np.array(legal)
            origins, cuts, future = zip(*[(at(source,3,r),at(source,4,r),
                                          [at(source,t,r) for t in (5,6)]) for r in legal])
            observed,predicted = batches(np.stack(origins),np.stack(cuts),np.stack(future),
                                         source_rows[:,0],source_rows[:,1],1)
            target = np.stack([[at(day,t,(first,a)) for t in (5,6)] for a in (0,1)])
            tested = [dict(tag=f"{first}{1-first}",origin=at(day,3,held),cut=at(day,4,held),
                           arm_cuts=np.tile(at(day,4,held),(2,1)),
                           other=at(source,3,held),first=first,early=1,true=target,
                           reader=PRIMARY,audit=HELD)]
            yield "dla",day,16,prefix,observed,predicted,tested


def branch(x):
    return x[1]-x[0]


def replay(q,test):
    kernels = np.stack([expm(m) for m in q])
    powers = [[np.linalg.matrix_power(p,i) for i in range(1,test["true"].shape[1]+1)] for p in kernels]
    turn = np.linalg.matrix_power(kernels[test["first"]],test["early"])
    start, measured = test["origin"],test["cut"]
    advanced = start@turn
    cuts = {"open":advanced,"measured":measured,"skip":start,"wrong_unit_prior":test["other"]@turn}
    if len(start) == 8:
        # Change only the level-conditional slope content; first two bits stay fixed.
        cuts["slope_swap_open"] = advanced.reshape(4,2)[:,::-1].ravel()
        cuts["slope_swap_measured"] = measured.reshape(4,2)[:,::-1].ravel()
    predictions = {name:np.stack([[z@p for p in a] for a in powers]) for name,z in cuts.items()}
    true = test["true"]
    separate = np.stack([[z@p for p in a] for z,a in zip(test["arm_cuts"],powers)])
    arrays = {"generator":q,"true":true,"reader":test["reader"],"audit":test["audit"],
              "factual_cuts":test["arm_cuts"],"factual_cut_forecasts":separate}
    arrays.update({name+"_cut":v for name,v in cuts.items()})
    arrays.update({name+"_future":v for name,v in predictions.items()})
    return cuts,predictions,arrays


def assess(test,cuts,predictions,arrays):
    records = []
    truth = test["true"]
    reader = test["reader"]
    delta = branch(truth)@reader
    skip_error = branch(predictions["skip"])@reader-delta
    observed_error = branch(predictions["measured"])@reader-delta
    factual_error = branch(arrays["factual_cut_forecasts"])@reader-delta
    mismatch = observed_error-factual_error
    for name,p in predictions.items():
        p_cut=cuts[name]
        d=branch(p)@reader-delta
        drift=d-skip_error
        d_observed=d-observed_error
        result = dict(cut_state=np.mean((p_cut-test["cut"])**2),
                      cut_in_query=np.mean(d_observed**2),
                      arm_level=np.mean(((p-truth)@reader)**2),
                      branch=np.mean(d**2), branch_last=np.mean(d[-1]**2),
                      branch_held_horizon=np.mean(d[2:]**2) if len(d)>2 else "",
                      branch_external=np.mean((branch(p-truth)@test["audit"])**2),
                      change=np.mean((((p-p_cut)-(truth-test["cut"]))@reader)**2),
                      drift_sq=np.mean(drift**2),
                      bias_cross=np.mean(2*skip_error*drift),
                      arm_imbalance_rms=np.sqrt(np.mean(mismatch**2)),
                      factual_context_rmse=np.sqrt(np.mean(factual_error**2)))
        assert np.isclose(result["branch"]-np.mean(skip_error**2),
                          result["drift_sq"]+result["bias_cross"])
        records.append((name,result))
    return records


def run(erk,dla,out):
    out.mkdir(parents=True,exist_ok=True)
    records = []
    for dataset,unit,n,prefix,obs,predicted,tests in (*folds_erk(erk),*folds_dla(dla)):
        for loss in ("endpoint","fm"):
            initialization = None
            for variant,rollin in (("observed_context",0.),("joint",.5)):
                q,theta,cost = fit(n,prefix,obs,predicted,loss,rollin,initialization)
                if rollin == 0:
                    initialization = theta
                for test in tests:
                    cuts,predictions,arrays = replay(q,test)
                    file = "_".join((dataset,unit,test["tag"],loss,variant))
                    np.savez_compressed(out/(file+".npz"),**arrays)
                    for name,score in assess(test,cuts,predictions,arrays):
                        records.append(dict(dataset=dataset,unit=unit,test=test["tag"],loss=loss,
                                            variant=variant,mode=name,train_objective=cost,**score))
    with (out/"RESULTS.csv").open("w",newline="") as file:
        table=csv.DictWriter(file,fieldnames=list(records[0]))
        table.writeheader()
        table.writerows(records)


if __name__ == "__main__":
    args=argparse.ArgumentParser()
    for p in ("erk","dla","output"):
        args.add_argument(p,type=Path)
    p=args.parse_args()
    run(p.erk,p.dla,p.output)
