"""Check well separation, ranking equivalence, replicate agreement, and held-label leakage."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import fit

d=pd.read_csv("early-wells.csv").rename(columns={"T":"T0"})
pred=np.load("predictions.npz");rep=np.load("replay/predictions.npz")
assert set(rep.files)==set(pred.files)
assert all(np.array_equal(pred[k],rep[k]) for k in pred)
checks=(Path("scores.json").read_bytes()==Path("replay/scores.json").read_bytes()
        and Path("early-wells.csv").read_bytes()==Path("replay/early-wells.csv").read_bytes())
assert checks
leaks=0;maxdiff=0.;records=0;err=0.;regret_diff=0.;total_menus=0
for name,ax in [("HTS007","line"),("HTS007","drug"),("Howard","line"),("Howard","plate")]:
    x=d[d.data==name].reset_index(drop=True);g=fit.folds(x,ax);arr=[]
    for n in np.unique(g):
        tr=np.flatnonzero(g!=n);te=np.flatnonzero(g==n)
        a=fit.forecast(x,tr,te,3.,True,3.);p=x.copy();p.loc[te,"y"]+=2000.
        b=fit.forecast(p,tr,te,3.,True,3.);leaks+=len(a)
        maxdiff=max(maxdiff,max(np.max(abs(a[k]-b[k])) for k in a));arr.extend(te)
    xs=x.iloc[arr].reset_index(drop=True)
    if ax=="drug":xs["menu"]=xs.menu+"|"+pd.Series(g[arr]).astype(str)
    st=f"{name}-{ax}/"
    i=pred[st+"early rank"];j=pred[st+"lag raw"];c=pred[st+"constant"]
    for _,u in xs.groupby("menu"):
        ix=u.index.to_numpy();total_menus+=1
        assert np.array_equal(i[ix].argsort(),j[ix].argsort()) and np.array_equal(i[ix].argsort(),c[ix].argsort())
    records+=len(arr)
assert maxdiff==0
dt=d[d.data=="HTS007"];both=[]
for (line,dose),sub in dt.groupby(["line","dose"]):
    pivot=sub.pivot(index="action",columns="batch",values="y").dropna()
    if len(pivot)<2 or pivot.shape[1]!=2:continue
    both.append({"line":line,"dose":dose,"winners":pivot.idxmax().tolist(),
                 "n":len(pivot),"same":bool(pivot.idxmax().nunique()==1)})
for _,m in d.groupby(["data","menu"]):
    assert not set(m.earlywell).intersection(set(",".join(m.latewell).split(",")))
out=dict(numeric_arrays_equal=len(pred.files),reconstructed_rows_equal=checks,all_wells_disjoint=True,
    future_replacement_models=leaks,max_change=maxdiff,raw_rate_timing_identical_ranks_all=total_menus,
    hts_same_winner_across_scoring_plates=sum(z["same"] for z in both),hts_paired_menus=len(both),
    high_dose_common_winners=[s for s in both if s["dose"]==max(v["dose"] for v in both)])
Path("verification.json").write_text(json.dumps(out,indent=2))
