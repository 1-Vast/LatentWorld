"""Forecast a held culture's measured branch difference at matched future dates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_panel(path):
    with np.load(path, allow_pickle=False) as data:
        keys = list(zip(data["batch"], data["condition"], data["days"]))
        if len(set(keys)) != len(keys):
            raise ValueError("Expected one measured library per batch, protocol and date")
        return dict(zip(keys, data["x"]))


def score(estimate, target):
    loss = np.sqrt(np.mean((estimate-target)**2, axis=-1))
    denom = np.linalg.norm(target, axis=-1)*np.linalg.norm(estimate, axis=-1)
    cosine = np.divide((target*estimate).sum(-1), denom, out=np.zeros_like(denom), where=denom>0)
    return {"macro_rmse":float(loss.mean()), "by_batch":loss.mean(axis=1).tolist(),
            "by_date":loss.mean(axis=0).tolist(),
            "mean_cosine":float(cosine.mean()) if np.any(denom>0) else None}


def main(panel, out):
    out.mkdir(parents=True, exist_ok=True)
    receipts = json.loads((panel.parent/"wot_source.json").read_bytes())
    assert digest(panel)==receipts["panel_sha256"]
    x = load_panel(panel)
    batches = ("C1","C2")
    arms = ("serum","2i")
    common = set.intersection(*(set(float(t) for b,c,t in x if b==batch and c==arm)
                                for batch in batches for arm in arms))
    dates = sorted(t for t in common if t>9)
    assert 9 in common and len(dates)>2
    eval_rows, early, start = [], [], []
    for batch in batches:
        eval_rows.append([[x[batch,a,t] for a in arms] for t in dates])
        early.append([x[batch,a,9.] for a in arms])
        start.append(x[batch,"Dox",8.])
    observed = np.asarray(eval_rows,dtype=float)
    early = np.asarray(early,dtype=float)
    start = np.asarray(start,dtype=float)
    d = observed[:,:,1] - observed[:,:,0]
    d9 = early[:,1] - early[:,0]
    historical = d[::-1].copy()
    matched_arms = observed[::-1]+(start-start[::-1])[:,None,None,:]
    np.testing.assert_allclose(matched_arms[:,:,1]-matched_arms[:,:,0],historical,atol=1e-12)
    correction = (d9-d9[::-1])[:,None,:]
    predictions = {"no_difference":np.zeros_like(d),
                   "history_mean":np.broadcast_to(historical.mean(axis=1,keepdims=True),d.shape),
                   "history_same_date":historical,
                   "day9_only":np.broadcast_to(d9[:,None,:],d.shape),
                   "history_plus_day9":historical+correction,
                   "half_day9_correction":historical+.5*correction}
    result = {name:score(p,d) for name,p in predictions.items()}
    full=out/"wot-predictions.npz"
    np.savez_compressed(full, **predictions, truth=d, dates=dates, observed=observed,
                        day9=early, starts=start, matched_arms=matched_arms)
    with np.load(full) as saved:
        for name in predictions:
            group_rmse=(np.linalg.norm(saved[name]-saved["truth"],axis=-1)/np.sqrt(d.shape[-1])).mean(axis=1)
            np.testing.assert_allclose(group_rmse,result[name]["by_batch"],atol=1e-12)
    counts={"batches":list(batches),"shared_late_dates":dates,"genes":d.shape[-1]}
    (out/"wot-summary.json").write_text(json.dumps(dict(counts=counts, metrics=result,
        source_sha256=digest(panel), predictions_sha256=digest(full)),indent=2)+"\n")
    print(counts)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("panel",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    main(args.panel,args.out)

