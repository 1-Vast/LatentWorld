"""Study-defined culture confounders and a separate absolute EC50 endpoint."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import rerank as rr

cfg = json.loads(Path("frozen.json").read_text())
d = rr.load("lymphoma")
ec = pd.read_excel(next(Path("raw").glob("s3-*6_ESM.xlsx")),sheet_name="EC50s",index_col=0)
ec = ec.loc[d["group"],d["actions"]].apply(pd.to_numeric,errors="raise").to_numpy()
assert np.isfinite(ec).all() and (ec > 0).all()
keep = ~np.isin(d["actions"],["Fluvistatin","Simvastatin","YM155"])
assert keep.sum() == 13
result = {}
for name,actions,y in [
        ("lymphoma-culture",d["actions"][keep],d["y"][:,keep]),
        ("lymphoma-absolute",d["actions"],-np.log2(ec))]:
    np.savez_compressed(name+".npz",**{**d,"actions":actions,"y":y})
    rr.run(name,cfg)
    scores = json.loads(Path(name+"-scores.json").read_text())
    opt,count = np.unique(actions[np.argmax(y,axis=1)],return_counts=True)
    result[name] = {"winners":dict(zip([str(v) for v in opt],count.tolist())),
                    "actions":actions.tolist(),"top1_and_top3":
                    {k:scores["scores"][k]["values"] for k in (
                        "direct","predicted top1","predicted top3","measured top1","measured top3",
                        "measured_direct","swap top1","swap top3","measured swap top3")}}
    pred = np.load(name+'-pred.npz')
    rng = np.random.default_rng(411)
    paired = {}
    for other in ("direct","measured_direct","measured swap top3"):
        difference = pred["measured top3"][:,1] - pred[other][:,1]
        draws = rng.integers(0,len(difference),(10000,len(difference)))
        paired[other] = dict(mean=float(difference.mean()),
            conditional_bootstrap=np.quantile(difference[draws].mean(1),[.025,.975]).tolist(),
            improved=int((difference < -1e-10).sum()),worsened=int((difference > 1e-10).sum()))
    result[name]["measured_top3_paired"] = paired
Path("lymphoma-controls.json").write_text(json.dumps(result,indent=2))
