"""Exploratory sensitivity after first scoring: bound a successor to observed D4 endpoints.

Fixed before running: fit the training transport to all 1024 D4-1 cells so its unbiased
constant is exactly their mean. Use kernel weights over sampled D2 training cells instead
of linear extrapolation. Keep the base experiment's cost scale and epsilon for all arms.
The exposed D6 samples serve only as a model-sensitivity check.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

from run import coupling, pcs

HERE = Path(__file__).resolve().parent


def run():
    with np.load(HERE/"sctie.npz") as f, np.load(HERE/"motif.npz") as m:
        x,a,g = f["x"].astype(float), f["a"].astype(float), f["group"]
        ma = m["a"].astype(float)
        assert np.array_equal(m["barcode"],f["barcode"])
    train = np.isin(g,["2-1","2-2","4-1"])
    rx = pcs(x[train],16)
    dest = np.flatnonzero(g=="4-1")
    truths = np.stack([x[g==k].mean(0) for k in ["6-1","6-2"]])
    pred,scored = {}, []
    for seed in [7,29,97]:
        rng = np.random.default_rng(seed)
        src = np.concatenate([rng.choice(np.flatnonzero(g==k),192,replace=False) for k in ["2-1","2-2"]])
        for label,aux in [("rna",None),("bin",a),("bin_shuffle",a),("motif",ma),("motif_shuffle",ma)]:
            aux = None if aux is None else aux.copy()
            if "shuffle" in label:
                prng = np.random.default_rng(seed+901)
                for group in ["2-1","2-2","2-3","4-1","4-2"]:
                    ix = np.flatnonzero(g==group)
                    aux[ix] = aux[prng.permutation(ix)]
            views = [(x,rx)]
            if aux is not None:
                views.append((aux,pcs(aux[train],8)))
            coords = [fn(v[src]) for v,fn in views]
            cross = [cdist(c,fn(v[dest]),"sqeuclidean") for c,(v,fn) in zip(coords,views)]
            scales = [max(1e-9,np.median(d)) for d in cross]
            p = coupling(np.mean([d/s for d,s in zip(cross,scales)],axis=0))
            mapped = [p@v[dest] for v,_ in views]
            paths = []
            for group,steps in [("4-2",1),("2-3",2)]:
                current = [v[g==group] for v,_ in views]
                for _ in range(steps):
                    d = np.mean([cdist(fn(q),c,"sqeuclidean")/s for q,(_,fn),c,s
                                 in zip(current,views,coords,scales)],axis=0)
                    weights = softmax(-d/.35,axis=1)
                    current = [weights@v for v in mapped]
                paths.append(current[0].mean(0))
            v = np.stack(paths)
            pred[f"s{seed}_{label}"] = v
            err = np.sqrt(np.mean((v[:,None]-truths)**2,axis=-1))
            scored.append({"arm":label,"seed":seed,"rmse":err.tolist()})
    np.savez_compressed(HERE/"bounded_predictions.npz",truth=truths,**pred)
    (HERE/"bounded.json").write_text(json.dumps(scored,indent=2))
    for label in ["rna","bin","bin_shuffle","motif","motif_shuffle"]:
        print(label,np.mean([s["rmse"] for s in scored if s["arm"]==label],axis=(0,2)))


if __name__=="__main__":
    run()
