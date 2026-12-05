"""Reconstruct BT474 schedules from the original spreadsheets and fit via augmented least squares."""
from datetime import timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
TRAIN = (1,3,5)
HOLD = (2,4)


def read_workbooks(n):
    source = HERE/"source"
    metadata = source/f"GH1950_{n}treat_conditions.xlsx"
    values = source/f"GH1950_{n}treat_working_mod_8_22.xlsx"
    book = load_workbook(metadata,read_only=True,data_only=True)
    sheet = book.active
    last,first_image,elapsed,replicates = [sheet[cell].value for cell in ("B6","B9","B12","B3")]
    book.close()
    assert abs((last-first_image).total_seconds()/3600 - elapsed)<1e-7 and replicates==12
    common = last - timedelta(days=n-1)
    book = load_workbook(values,read_only=True,data_only=True)
    raw = [row[:replicates+1] for row in book.active.values if isinstance(row[0],(int,float))]
    book.close()
    times = np.array([row[0] for row in raw])
    start_h = (common-first_image).total_seconds()/3600
    boundaries = start_h + 24*np.arange(-1,7)
    indices = np.searchsorted(times,boundaries,side="right")-1
    assert min(indices)>=0 and np.all(np.diff(times)>0)
    measured = np.array([raw[i][1:] for i in indices],dtype=float)
    assert measured.shape==(8,12) and np.all(np.isfinite(measured)) and np.min(measured)>0
    log_relative = np.log(measured/measured[1])
    return log_relative,dict(last=str(last),first_image=str(first_image),B12=float(elapsed),derived_first=str(common),
                             selected_elapsed_hours=times[indices].tolist(),slack_hours=(boundaries-times[indices]).tolist(),
                             input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (metadata,values)})


def regression(x, y):
    x,y=np.array(x),np.array(y)
    penalty=np.eye(x.shape[1])[1:]
    return np.linalg.lstsq(np.vstack((x,penalty)),np.r_[y,np.zeros(len(penalty))],rcond=None)[0]


def features(mode, x, slope, exposure):
    out=[1.]
    if mode!="average":
        out.append(x)
    if mode in ("growth","B2"):
        out.append(slope)
    if mode in ("exposure","B2"):
        out.append(exposure)
    return out


def fit_states(tables,mode):
    training={a:([],[]) for a in (False,True)}
    for n in TRAIN:
        data=tables[n]
        for d in range(6):
            x = data[d+1]
            growth=x-data[d]
            xx,yy=training[d<n]
            for w in range(len(x)):
                xx.append(features(mode,x[w],growth[w],min(n,d)))
                yy.append(data[d+2,w]-x[w])
    return {a:regression(x,y) for a,(x,y) in training.items()}


def independent_day_features(day,span):
    exp=min(day,span)
    return [1.,day,exp,day*exp]


def direct_model(tables):
    xx,yy=[],[]
    for n in TRAIN:
        for d in range(1,7):
            for value in tables[n][d+1]:
                xx.append(independent_day_features(d,n))
                yy.append(value)
    return regression(xx,yy)


def trajectory(tables,n,coeff,mode,restart=False):
    table=tables[n]
    current=table[1].copy()
    growth=current-table[0]
    obs=[]
    for d in range(6):
        if restart and d==3:
            current=table[4].copy()
            growth=current-table[3]
        phi=np.array([features(mode,z,v,min(n,d)) for z,v in zip(current,growth)])
        growth=phi@coeff[d<n]
        current=current+growth
        obs.append(current.copy())
    return np.array(obs)


def compute():
    tables,meta={},{}
    for n in range(1,6):
        tables[n],meta[n]=read_workbooks(n)
    assert len({v["derived_first"] for v in meta.values()})==1
    weights={k:fit_states(tables,k) for k in ("B1","B2","growth","exposure","average")}
    horizon=direct_model(tables)
    details={}
    for n in HOLD:
        truth=tables[n][2:]
        arms={mode:trajectory(tables,n,par,mode) for mode,par in weights.items()}
        for mode in ("B1","B2"):
            arms[mode+"_restart"]=trajectory(tables,n,weights[mode],mode,restart=True)
        arms["persistence"]=np.zeros_like(truth)
        arms["direct"]=np.vstack([np.full(12,np.dot(horizon,independent_day_features(d,n))) for d in range(1,7)])
        details[n]={"observed_day6_mean":float(truth[-1].mean()),"metrics":{
            name:{"rmse_by_day":np.sqrt(np.mean((p-truth)**2,axis=1)).tolist(),
                  "mean_day6":float(p[-1].mean())} for name,p in arms.items()}}
    diff={k:details[4]["metrics"][k]["mean_day6"]-details[2]["metrics"][k]["mean_day6"] for k in details[2]["metrics"]}
    diff["observed"]=details[4]["observed_day6_mean"]-details[2]["observed_day6_mean"]
    return {"metadata":meta,"conditions":details,"day6_mean_difference_4_minus_2":diff,
            "direct_coefficients":horizon.tolist(),"dynamic_coefficients":{m:{str(int(k)):v.tolist() for k,v in fit.items()} for m,fit in weights.items()}}


if __name__=="__main__":
    results=compute()
    expected={Path(row["path"]).name:row["sha256"] for row in json.loads((HERE/"sources.json").read_text(encoding="utf8"))["files"]}
    observed={name:value for row in results["metadata"].values() for name,value in row["input_sha256"].items()}
    assert len(observed)==10 and observed==expected
    results["verified_source_hashes"]=len(observed)
    errors={}
    for mode in ("B1","B2"):
        original=json.loads((HERE/f"{mode}.json").read_text(encoding="utf8"))
        for n in HOLD:
            reconstructed=results["conditions"][n]["metrics"]
            for key,method in (("open",mode),("restart",mode+"_restart"),("average","average"),("direct","direct"),("persistence","persistence")):
                errors[f"{mode}/{n}/{key}"]=float(np.max(np.abs(np.array(original["rmse"][str(n)][key])-reconstructed[method]["rmse_by_day"])))
    results["comparison_max_absolute_differences"]=errors
    b2=json.loads((HERE/"B2.json").read_text(encoding="utf8"))
    differences=results["day6_mean_difference_4_minus_2"]
    results["checked_B2_contrasts"]={key:abs(differences[k]-b2["final_mean_difference_4_minus_2"][key])
                                      for key,k in (("open","B2"),("restart","B2_restart"),("direct","direct"),
                                                    ("average","average"),("persistence","persistence"),("observed","observed"))}
    assert max([*errors.values(),*results["checked_B2_contrasts"].values()])<1e-12
    assert max(abs(results["conditions"][n]["observed_day6_mean"]-b2["observed_mean"][str(n)][-1]) for n in HOLD)<1e-12
    (HERE/"independent.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(results["day6_mean_difference_4_minus_2"])
    print(errors)
