"""Forecast recorded longitudinal population counts under continued exposure and withdrawal."""
import json
from pathlib import Path

import numpy as np
import openpyxl

HERE = Path(__file__).resolve().parent
TRAIN = (1,3,5)
TEST = (2,4)
DAYS = 6


def observed():
    result, ages = {}, {}
    for n in range(1,6):
        def sheet(suffix):
            return openpyxl.load_workbook(next((HERE/"source").glob(f"*_{n}treat_{suffix}*.xlsx")),
                                          read_only=True,data_only=True).active
        final = float(sheet("conditions")["B12"].value)
        start = final-24*(n-1)
        assert abs(start-41.0333333333)<1e-6
        arr = np.asarray(list(sheet("working").values),dtype=float)
        arr = arr[np.isfinite(arr[:,0])]
        assert np.all(np.diff(arr[:,0])>0)
        times = start+24*np.arange(-1,DAYS+1)
        idx = np.searchsorted(arr[:,0],times+1e-8,side="right")-1
        assert min(idx)>=0
        lag = times-arr[idx,0]
        values = arr[idx,1:]
        assert np.isfinite(values).all() and min(values.ravel())>0 and values.shape==(8,12)
        assert min(lag)>-1e-6 and max(lag)<8
        result[n] = np.log(values/values[1])
        ages[n] = lag.tolist()
    return result,ages


def fit(x,y):
    penalty=np.eye(x.shape[1])
    penalty[0,0]=0
    return np.linalg.solve(x.T@x+penalty,x.T@y)


def direct_features(day,n,count):
    cumulative = min(day,n)
    return np.tile([1.,day,cumulative,day*cumulative],(count,1))


def features(x,last,n,t,kind):
    cols = [np.ones_like(x),x]
    if kind in ("growth","history"):
        cols.append(last)
    if kind in ("exposure","history"):
        cols.append(np.full_like(x,min(t,n)))
    return np.column_stack(cols)


def simulate(data,kind):
    design={0:[],1:[]}
    responses={0:[],1:[]}
    direct_x,direct_y=[],[]
    for n in TRAIN:
        for t in range(DAYS):
            action=int(t<n)
            x=data[n][t+1]
            delta=data[n][t+2]-x
            design[action].append(features(x,x-data[n][t],n,t,kind))
            responses[action].append(delta)
            direct_x.append(direct_features(t+1,n,len(x)))
            direct_y.append(data[n][t+2])
    coeff={a:fit(np.vstack(design[a]),np.concatenate(responses[a])) for a in design}
    avg={a:float(np.mean(responses[a])) for a in design}
    direct=fit(np.vstack(direct_x),np.concatenate(direct_y))
    pred={}
    for n in TEST:
        current=data[n][1]
        runs={k:[current.copy()] for k in ("open","restart","direct","average","persistence","one_step")}
        for t in range(DAYS):
            a=int(t<n)
            for arm in ("open","restart","one_step"):
                x=runs[arm][-1]
                last=(x-runs[arm][-2]) if t else current-data[n][0]
                if arm=="one_step" or (arm=="restart" and t==3):
                    x=data[n][t+1]
                    last=x-data[n][t]
                elif arm=="restart" and t==4:
                    last=x-data[n][4]
                runs[arm].append(x+features(x,last,n,t,kind)@coeff[a])
            runs["average"].append(runs["average"][-1]+avg[a])
            runs["persistence"].append(current.copy())
            runs["direct"].append(direct_features(t+1,n,len(current))@direct)
        pred[n]={k:np.stack(v) for k,v in runs.items()}
    return pred,coeff


def score(pred,data):
    return {str(n):{arm:np.sqrt(np.mean((v[1:]-data[n][2:])**2,axis=1)).tolist()
                    for arm,v in arms.items()} for n,arms in pred.items()}


def execute(kind):
    data,ages=observed()
    pred,co=simulate(data,kind)
    poison={k:v.copy() for k,v in data.items()}
    for n in TEST:
        poison[n][2:]=100.
    blind,_=simulate(poison,kind)
    for n in TEST:
        np.testing.assert_array_equal(blind[n]["open"],pred[n]["open"])
    res={"rmse":score(pred,data),"coeff":{str(k):v.tolist() for k,v in co.items()},
         "sampling_lag_hours":ages,"holdout":TEST,"train":TRAIN,
         "mean_prediction":{str(n):{a:v.mean(1).tolist() for a,v in arms.items()} for n,arms in pred.items()},
         "observed_mean":{str(n):data[n][1:].mean(1).tolist() for n in TEST}}
    if kind=="history":
        res["ablation"]={}
        for arm in ("state","growth","exposure"):
            alt,_=simulate(data,arm)
            res["ablation"][arm]=score(alt,data)
        res["final_mean_difference_4_minus_2"] = {
            a:float(pred[4][a][-1].mean()-pred[2][a][-1].mean()) for a in pred[4]}
        res["final_mean_difference_4_minus_2"]["observed"]=float(data[4][-1].mean()-data[2][-1].mean())
    result=HERE/("B1.json" if kind=="state" else "B2.json")
    result.write_text(json.dumps(res,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print({n:{a:round(val[-1],5) for a,val in arms.items()} for n,arms in res["rmse"].items()})


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=["state","history"])
    execute(parser.parse_args().kind)
