"""Independently score exported forecasts against the original held-out observations."""
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
RESEARCH = OUT.parent
SOURCE = {
    "cuomo":RESEARCH/"2026-12-01-server-rollout/inputs/cuomo.npz",
    "jerber":RESEARCH/"2026-12-01-partial-observation/intervals/jerber_means.npz",
    "sctie":RESEARCH/"2026-12-02-staged-world/pretrain/data/sctie.npz",
}


def main():
    scores = json.loads((OUT/"scores.json").read_text())
    inputs = {**{k+".npz":v for k,v in SOURCE.items()},
              **{p:OUT/p for p in ["motif.npz","PROTOCOL.md","run.py"]},
              "clock_head.py":RESEARCH/"2026-12-02-staged-world/tau/clock_head.py"}
    for filename,path in inputs.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest()==scores["sha256"][filename]
    result = {}
    for name in ["cuomo","jerber"]:
        with np.load(SOURCE[name]) as f, np.load(OUT/f"{name}_predictions.npz") as pred:
            series = f["mean"]
            eligible = (f["cells" if name=="cuomo" else "counts"].min(1)>=10) & np.isfinite(series).all((1,2))
            test = eligible & (f["split"]=="test" if name=="cuomo" else f["unit"]=="pool1")
            ids = f["experiment" if name=="cuomo" else "donor"][test]
            truth = series[test,1:].astype(float)
            assert np.array_equal(pred["ids"],ids) and np.array_equal(pred["truth"],truth)
            max_diff = 0.
            for arm, saved in scores[name]["scores"].items():
                per_row = np.linalg.norm(pred[arm]-truth,axis=-1)/np.sqrt(truth.shape[-1])
                groups = np.unique(ids)
                vals = np.stack([per_row[ids==g].mean(0) for g in groups])
                expected = np.stack([saved["by_group"][g] for g in groups])
                max_diff = max(max_diff, abs(vals-expected).max(),abs(vals.mean(0)-saved["macro"]).max())
            result[name] = {"groups":len(groups),"max_rmse_difference":float(max_diff)}
    with np.load(SOURCE["sctie"]) as f, np.load(OUT/"sctie_predictions.npz") as pred:
        x,group = f["x"].astype(float), f["group"]
        day = [x[group==g] for g in ["6-1","6-2"]]
        target = np.array([[t.mean(0),t.std(0)] for t in day])
        assert np.allclose(pred["truth"],target,atol=1e-14,rtol=0)
        maxi = 0.
        for row in scores["sctie"]["scores"]:
            value = pred[f"s{row['seed']}_{row['arm']}"]
            diff = value[:,None,:,:]-target[None,:,:,:]
            rmse = np.linalg.norm(diff,axis=3)/np.sqrt(target.shape[-1])
            maxi = max(maxi,float(abs(rmse-row["rmse"]).max()))
        train_shift = x[group=="4-1"].mean(0)-.5*(x[group=="2-1"].mean(0)+x[group=="2-2"].mean(0))
        actual = target[:,0]-x[group=="4-2"].mean(0)
        cosine = (actual@train_shift)/(np.linalg.norm(actual,axis=1)*np.linalg.norm(train_shift))
        result["sctie"] = {"scores_recomputed":len(scores["sctie"]["scores"])*8,
            "max_rmse_difference":maxi,"observed_shift_cosines":cosine.tolist(),
            "train_shift_rms":float(np.sqrt(np.mean(train_shift**2))),
            "target_shift_rms":np.sqrt(np.mean(actual**2,axis=1)).tolist()}
    with np.load(OUT/"bounded_predictions.npz") as pred:
        assert np.allclose(pred["truth"],target[:,0],atol=1e-14,rtol=0)
        rows = json.loads((OUT/"bounded.json").read_text())
        diff = []
        for row in rows:
            values = pred[f"s{row['seed']}_{row['arm']}"][:,None]-target[:,0]
            calc = np.linalg.norm(values,axis=2)/np.sqrt(target.shape[-1])
            diff.append(np.abs(calc-np.array(row["rmse"])).max())
        result["bounded_sctie"] = {"scores_recomputed":4*len(rows),"max_rmse_difference":float(max(diff))}
    assert max(result[n]["max_rmse_difference"] for n in result) < 1e-12
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
