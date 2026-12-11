"""Independent scoring of released native, new-source, and functional measurements."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


def verify():
    errors = {}
    def check(name, actual, recorded):
        err = abs(float(actual) - recorded)
        assert err < 2e-6, (name, err)
        errors[name] = err
    def read(path):
        return json.loads((ROOT/path).read_text(encoding="utf-8"))

    native = read("native/scores.json")
    with np.load(ROOT/"native/predictions.npz") as d:
        ids = d["donor"]
        for name,value in native["rmse"].items():
            y = d["truth_start" if native["targets"][name]=="x" else "truth_end"]
            e = np.sqrt(np.mean((d[name].astype(float)-y)**2,axis=1))
            check("native/"+name, np.mean([e[ids==s].mean() for s in np.unique(ids)]), value)

    function = read("function/scores.json")
    raw = ROOT/"function/archive-predictions.csv"
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==function["sha256"]
    with raw.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for item in function["generations"]:
        sub = [r for r in rows if (r["system"],r["train_system"],int(r["gen"]))==
               (item["target"],item["source"],item["gen"])]
        p = np.array([float(r["p"]) for r in sub])
        y = np.array([float(r["cv"]) for r in sub])
        selected = abs(p-min(p))<=1e-7
        key = f"function/{item['source']}/{item['target']}/{item['gen']}/"
        check(key+"regret", y[selected].mean()-min(y), item["regret"])
        check(key+"random", y.mean()-min(y), item["random"])
        hits=[]
        for i in range(len(p)):
            for j in range(i):
                if abs(y[i]-y[j])>1e-7:
                    hits.append(.5 if abs(p[i]-p[j])<=1e-7 else float((p[i]>p[j])==(y[i]>y[j])))
        check(key+"pair",np.mean(hits),item["pair_accuracy"])

    for name in ("GSE108503","GSE309939"):
        out=read(f"external/{name}_result.json")
        raw=ROOT/f"external/{name}_prediction.npz"
        assert hashlib.sha256(raw.read_bytes()).hexdigest()==out["forecast_sha256"]
        paths=[p for p in (ROOT/"external/sources").glob("*.npz")
               if hashlib.sha256(p.read_bytes()).hexdigest()==out["endpoint_sha256"]]
        assert len(paths)==1
        with np.load(raw) as pred,np.load(paths[0]) as end:
            expr=pd.DataFrame(end["expression"].T,index=end["genes"])
            rank=expr.loc[pred["background"]].rank(method="average")
            pct=((rank-.5)/len(rank)).astype("float32").loc[pred["genes"]].astype("float64")
            y=((pct-pct.mean(axis=0))/pct.std(axis=0,ddof=0)).mean(axis=1).to_numpy()
            assert not set(end["sample_ids"]) & set(pred["sample_ids"])
            for model,rmse in out["rmse"].items():
                check("external/"+name+"/"+model, np.sqrt(np.mean((pred[model]-y)**2)), rmse)
    return dict(checks=len(errors), max_abs_error=max(errors.values()), by_family={
        f:max(e for k,e in errors.items() if k.startswith(f+"/")) for f in ("native","function","external")})


if __name__=="__main__":
    result=verify()
    (ROOT/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
