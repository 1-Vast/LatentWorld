"""Exploratory ablation of the predicted increment on mitochondrial versus nuclear RNA."""
import argparse
import json
from pathlib import Path
import numpy as np

def rmse(p,y):
    return float(np.sqrt(np.mean((p-y)**2,axis=1)).mean())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folds",type=Path);ap.add_argument("annotation",type=Path);ap.add_argument("out",type=Path)
    args=ap.parse_args(); ann=json.loads(args.annotation.read_text())["features"]
    records=[]
    for f in sorted((args.folds/"cuomo").glob("*/test.npz")):
        with np.load(f) as q,np.load(f.parent/"open_model.npz") as m:
            mt=np.array([ann[g]["chromosome"]=="MT" for g in q["genes"]])
            assert 0<mt.sum()<len(mt)
            for label,mask in [("mt",mt),("nuclear",~mt)]:
                extra=q["path_extra24"]*mask
                if extra.shape[:2]!=q["p"].shape: raise ValueError("Expected population-by-stage-by-gene increments")
                delta=[]
                for s in range(q["p"].shape[1]):
                    inc=extra[:,s]
                    delta.append(inc+((inc@m["second"][s+1])@m["axes"].T))
                pred=q["sham"]+np.einsum("ns,sng->ng",q["p"],np.stack(delta))
                for stage in np.unique(q["stage"]):
                    take=q["stage"]==stage
                    d=np.stack([q["delta_b"][take],q["delta_a"][take]],axis=1)-q["plate_drift24"][take]
                    u=q["plate_extra24"][take]
                    rec=dict(culture=f.parent.name,stage=int(stage),part=label,n_genes=int(mask.sum()),
                        extra24_mse_gain=float((d[:,:,mask]**2-(d[:,:,mask]-u[:,:,mask])**2).mean()),
                        sham48=rmse(q["sham"][take],q["y"][take]),part48=rmse(pred[take],q["y"][take]),
                        all48=rmse(q["open"][take],q["y"][take]))
                    records.append(rec)
                if label=="mt":mt_pred=pred.copy()
                else:np.testing.assert_allclose(mt_pred+pred-q["sham"],q["open"],atol=1e-11)
    strata={}
    for s in sorted({v["stage"] for v in records}):
        for label in ("mt","nuclear"):
            subset=[v for v in records if v["stage"]==s and v["part"]==label]
            strata[f"{s}/{label}"]={k:float(np.mean([v[k] for v in subset])) for k in
                ("extra24_mse_gain","sham48","part48","all48")}
    args.out.write_text(json.dumps(dict(strata=strata,records=records,
        design="Post-lock empirical control. Mean gene-level cross-plate MSE gain over inferred-clock drift, and 48h full-profile RMSE after passing only one coordinate group of the predicted first increment, retaining the full source state and second map."),indent=2)+"\n")
if __name__=="__main__":
    main()
