"""Post hoc attribution control: directly regress local endpoint slopes on origin residuals."""
import json
from pathlib import Path

import numpy as np

from phase import CARRY, GAIN, error, reference_parts
import run


def predict(train, x, kernel, prior, carry, gain):
    origin = train[:,0] - train[:,0].mean(axis=0)
    endpoint = train[:,2] - train[:,2].mean(axis=0)
    energy = np.mean(origin**2, axis=0)
    numerator = np.mean(origin*(endpoint-carry*origin), axis=0)
    slope = (kernel @ numerator) / np.maximum(kernel @ energy + prior*energy.mean(), 1e-10)
    return train[:,2].mean(axis=0) + (carry + gain*slope)*(x-train[:,0].mean(axis=0))


def fit_local_predict(train, dx, dy, query):
    _,_,near,stage,_ = reference_parts(train)
    best = None
    kernels = [np.ones_like(near), (stage[:,None]==stage[None]).astype(float), np.eye(len(stage)), near]
    for i, gram in enumerate(kernels):
        kernel = gram / gram.sum(axis=1,keepdims=True)
        for prior in (0.01, 0.25):
            for gain in GAIN:
                for carry in CARRY:
                    y = predict(train,dx,kernel,prior,carry,gain)
                    risk = error(y,dy)
                    if best is None or risk < best[0]-1e-12:
                        pred = predict(train,query,kernel,prior,carry,gain)
                        best = (risk,pred,[i,prior,gain,carry])
    return best[1], dict(dev=best[0], parameters=best[2])


def main():
    out = Path("local-control")
    out.mkdir(exist_ok=False)
    for key, fold in run.folds():
        train,dx,dy,q,genes,groups,_ = run.training(fold)
        pred, config = fit_local_predict(train,dx,dy,q)
        np.savez_compressed(out/(key+".npz"), pred=pred, groups=groups, parameters=config["parameters"], dev=config["dev"])
    run.write(out/"predictions.json",{p.name:run.digest(p) for p in out.glob("*.npz")})
    result = {}
    for key, fold in run.folds():
        p = np.load(out/(key+".npz"))
        target = run.outcomes(fold)
        for g in set(p["groups"]):
            sel = p["groups"]==g
            result[key+"/"+str(g)] = float(np.linalg.norm(p["pred"][sel]-target[sel],axis=1).mean()/np.sqrt(target.shape[1]))
    run.write(out/"scores.json",result)


if __name__ == "__main__":
    main()
