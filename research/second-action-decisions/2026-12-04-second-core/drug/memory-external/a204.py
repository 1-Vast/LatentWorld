"""External transfer of constant-exposure curves to the A204 switch panel."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import openpyxl


def curve(day, observations, value):
    assert min(observations) <= day <= max(observations)
    return float(np.interp(day, observations, value))


def load_panel():
    book = openpyxl.load_workbook("a204.xlsx", read_only=True, data_only=True)
    rows = list(book["Figure 1"].values)
    assert rows[78][1] == "Figure 1G"
    days = np.array([r[2] for r in rows[81:90]], dtype=float)
    assert list(days) == [1, 4, 7, 11, 14, 18, 21, 25, 28]
    counts = {}
    for i in range(3, 50, 3):
        [label] = [v for v in rows[79][i:i+3] if v]
        assert rows[80][i] == "Average"
        drugs = label.lower().split("+")
        counts[(drugs[0], drugs[-1])] = [r[i] for r in rows[81:90]]
    return days, counts


def evaluate(day1_origin):
    days, counts = load_panel()
    drugs = sorted({a for a, b in counts})
    assert len(counts) == 16 and len(drugs) == 4
    origin = 1 if day1_origin else 0
    times = days - origin
    s = 14 - origin
    grid = times if origin else np.r_[0, times]
    curves = {}
    for a in drugs:
        full = np.log(counts[a, a])
        curves[a] = full if origin else np.r_[0, full]
    record = []
    for (a, b), ns in counts.items():
        if a == b:
            continue
        mid = np.log(ns[4])
        ga = lambda t: curve(t, grid, curves[a])
        gb = lambda t: curve(t, grid, curves[b])
        assert abs(mid-ga(s)) < 1e-12
        for j in range(5, 9):
            t = times[j]
            clock = ga(s) + gb(t)-gb(s)
            kernel = ga(t)-ga(t-s)+gb(t-s)
            restart = ga(s)+gb(t-s)
            predictions = dict(kernel=kernel, clock=clock, restart=restart,
                               constant=(s*ga(t)+(t-s)*gb(t))/t, midpoint=(clock+kernel)/2,
                               measured_restart=mid+gb(t-s), measured_clock=mid+gb(t)-gb(s),
                               measured_kernel=mid+kernel-ga(s), continue_first=ga(t))
            record.append(dict(a=a,b=b,day=int(days[j]),obs=float(np.log(ns[j])),
                               continue_log=ga(t),pred=predictions))
    summary = {}
    for day in [None, 28]:
        sub = [r for r in record if not day or r["day"]==day]
        scores = {}
        for m in sub[0]["pred"]:
            errors = np.array([r["pred"][m]-r["obs"] for r in sub])
            scores[m] = dict(rmse=float(np.sqrt(np.mean(errors**2))),
                             contrast_sign=int(sum(np.sign(r["pred"][m]-r["continue_log"])
                                           == np.sign(r["obs"]-r["continue_log"]) for r in sub)),
                             n=len(sub))
            if day:
                regrets, orders, hits = [], [], 0
                table = {(r['a'],r['b']):r for r in sub}
                for a in drugs:
                    oo=np.array([curves[a][-1] if b==a else table[a,b]["obs"] for b in drugs])
                    pp=np.array([curves[a][-1] if b==a else table[a,b]["pred"][m] for b in drugs])
                    tied=np.isclose(pp,pp.min(),atol=1e-12,rtol=0)
                    regrets.append(float(oo[tied].mean()-oo.min()))
                    hits+=float(np.isclose(oo[tied],oo.min()).mean())
                for a,b in combinations(drugs,2):
                    x,y=table[a,b],table[b,a]
                    d=x["obs"]-y["obs"]
                    pd=x["pred"][m]-y["pred"][m]
                    orders.append((d,pd))
                scores[m].update(hit=hits/4,regret=float(np.mean(regrets)),
                                 order_rmse=float(np.sqrt(np.mean([(d-pd)**2 for d,pd in orders]))))
        summary[str(day or "all")] = scores
    end={(r['a'],r['b']):r for r in record if r['day']==28}
    calibration = []
    for a,b in combinations(drugs,2):
        c,d=sorted(set(drugs)-{a,b})
        get = lambda i,j,key: np.array([end[i,j]["obs"],end[j,i]["obs"]]) if key=="obs" else np.array([end[i,j]["pred"][key],end[j,i]["pred"][key]])
        yo,co,lo=[get(a,b,k) for k in ["obs","clock","kernel"]]
        yt,ct,lt=[get(c,d,k) for k in ["obs","clock","kernel"]]
        delta=lo-co
        weight=float(np.clip((yo-co)@delta/(delta@delta),0,1)) if delta@delta else .5
        best=float(((yo-lo)**2).sum() < ((yo-co)**2).sum())
        mid=(ct+lt)/2
        preds=dict(fitted=(1-weight)*ct+weight*lt, choose_clock=(1-best)*ct+best*lt,
                   midpoint=mid, clock=ct, kernel=lt,
                   mean_residual=mid+(yo-(co+lo)/2).mean(),
                   copy_difference=np.mean(mid)+np.array([1,-1])*(yo[0]-yo[1])/2)
        calibration.append(dict(fit=[a,b],test=[c,d],weight=weight,obs=yt.tolist(),
                                pred={k:v.tolist() for k,v in preds.items()}))
    calibration_scores={}
    for k in calibration[0]["pred"]:
        errors=np.array([np.subtract(x["pred"][k],x["obs"]) for x in calibration])
        calibration_scores[k]=dict(level_rmse=float(np.sqrt(np.mean(errors**2))),
                                   order_rmse=float(np.sqrt(np.mean((errors[:,0]-errors[:,1])**2))))
    reversal=max(abs(end[a,b]["pred"]["kernel"]-end[b,a]["pred"]["clock"]) for a,b in end)
    return dict(day1_origin=day1_origin, scores=summary, reversal_error=reversal, calibration=calibration,
                paired_scores=calibration_scores, rows=record)


if __name__ == "__main__":
    outputs=[evaluate(x) for x in [False,True]]
    assert outputs[0]["reversal_error"] < 1e-12
    Path("a204-results.json").write_text(json.dumps(outputs,indent=2,allow_nan=False))
    for v in outputs:
        print(v['day1_origin'],v['reversal_error'],
              {k:round(v['scores']['28'][k]['rmse'],4) for k in v['scores']['28']},
              v['paired_scores'])
