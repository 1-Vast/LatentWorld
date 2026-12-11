"""Post-selection negative control for exchanging the first increment of a compressed state."""
import argparse
import json
from pathlib import Path

import numpy as np

from verify_clone import DATA, Replay, error, folds_for, swap_errors


def paired(delta):
    rng = np.random.default_rng(13067)
    sampled = delta[rng.integers(len(delta),size=(5000,len(delta)))]
    return dict(own_minus_wrong=float(delta.mean()), wins=int(np.sum(delta < -1e-10)),
                descriptive_ci95=np.percentile(sampled.mean(1),[2.5,97.5]).tolist())


def run(data, base):
    with np.load(data,allow_pickle=False) as d:
        counts = d["count"]
        m,e = (counts[:,1:3]>0).all(1),(counts[:,3:5]>0).all(1)
        use = (counts[:,0]>0) & (m|e)
        x,ids = d["x"][use].astype(float),d["clone"][use]
        mid,end = m[use],e[use]
    folds = folds_for(ids,mid,end)
    all_units, all_folds = [], []
    for f in range(5):
        fit = folds != f
        test = (folds == f) & end
        model = Replay(base/f"fold{f}"/"open.npz")
        origin = model.encode(x[test,0,None,:], 0)
        z = model.advance(origin, 0, 1)
        truth = x[test,3] - x[test,4]
        origin_tr = model.encode(x[fit,0,None,:], 0)
        z_tr = model.advance(origin_tr, 0, 1)
        center = z_tr.mean(0)
        # Least-squares scalar retention per arm, learnt from training-origin forecasts
        # alone. It captures shared contraction, leaving only the remainder eligible for exchange.
        centered0 = origin_tr-origin_tr.mean(0)
        rho = (centered0*(z_tr-center)).sum(axis=(0,2)) / np.sum(centered0**2,axis=(0,2))

        def predict(middle):
            arms = model.decode(model.advance(middle, 1, 1), 2)
            return arms[...,0,:] - arms[...,1,:]

        learned_anchor = center + rho[:,None]*(origin-origin_tr.mean(0))
        null = np.broadcast_to(center,z.shape)
        mechanisms = {
            "trained_increment":(z,origin),
            "constant_middle_increment":(null,origin),
            "trained_middle_exchange":(z,np.zeros_like(z)),
            "retention_adjusted_exchange":(z,learned_anchor),
            "branch_contrast_exchange":(z,np.broadcast_to(z.mean(1,keepdims=True),z.shape)),
        }
        fold_values = {}
        for name,(middle,anchor) in mechanisms.items():
            exchanged = anchor[:,None] + (middle-anchor)[None,:]
            own = error(predict(middle),truth)
            off = swap_errors(predict(exchanged),truth)
            fold_values[name] = (own,off)
        with np.load(base/f"fold{f}"/"held.npz",allow_pickle=False) as saved:
            np.testing.assert_array_equal(ids[test], saved["ids"])
            np.testing.assert_allclose(fold_values["trained_increment"][1], swap_errors(saved["swapped_updates"],truth),atol=1e-10)
            np.testing.assert_allclose(fold_values["trained_middle_exchange"][1], swap_errors(saved["swapped_mid"],truth),atol=1e-10)
        all_folds.append(dict(fold=f, training_only_retention=rho.tolist(),
                              trained_z4_sd=float(np.std(z,axis=0).mean()), origin_z2_sd=float(np.std(origin,axis=0).mean())))
        for j, identity in enumerate(ids[test]):
            all_units.append(dict(id=str(identity),fold=f,loss={k:[float(own[j]),float(wrong[j])] for k,(own,wrong) in fold_values.items()}))
    reports = {}
    for name in all_units[0]["loss"]:
        scores = np.array([unit["loss"][name] for unit in all_units])
        reports[name] = dict(own=float(scores[:,0].mean()),wrong=float(scores[:,1].mean()),**paired(scores[:,0]-scores[:,1]))
    return dict(n=len(all_units), by_method=reports, training_geometry=all_folds, units=all_units)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=run(args.data,args.run)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result["by_method"],indent=2))
