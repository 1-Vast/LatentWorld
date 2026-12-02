from pathlib import Path
import hashlib
import json
import pickle

import numpy as np

ROOT = Path(__file__).resolve().parent
ARC = Path("/root/autodl-tmp/lcw_three_tests_20261202a")


def dump(name, data):
    (ROOT / (name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False))


def save_model(name, obj):
    with (ROOT / "weights" / (name+".pkl")).open("wb") as file:
        pickle.dump(obj, file)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit(x, y, penalty):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(0), y.mean(0)
    scale = np.sqrt(np.mean((x-mx)**2, axis=0))
    scale[scale < 1e-7] = 1
    u = (x-mx)/scale
    k = u @ u.T / x.shape[1]
    return mx, my, scale, (u.T @ np.linalg.solve(k + penalty*np.eye(len(k)), y-my))/x.shape[1]


def pred(model, x):
    mx, my, scale, w = model
    return my + ((x-mx)/scale) @ w


def err(p, y):
    return np.sqrt(np.square(p-y).mean(-1))


def folds(ids, n):
    rank = sorted(range(len(ids)), key=lambda i: hashlib.sha256(("stage3-v1:"+str(ids[i])).encode()).digest())
    out = np.empty(len(ids), int)
    out[rank] = np.arange(len(ids)) % n
    return out


def choose(prefix, start, changes, run):
    cfg = dict(start)
    archive, params, trace = {}, {}, []
    def score(c, label):
        model, output, loss = run(c)
        params[label]=model
        archive[label]=output
        return float(loss)
    best=score(cfg, "initial")
    for n,(key,val) in enumerate(changes,1):
        cand=dict(cfg)
        cand[key]=val
        loss=score(cand, "r%02d"%n)
        accepted=loss<best-1e-10
        trace.append(dict(round=n,change=[key,val],prior=best,loss=loss,accept=accepted))
        if accepted:
            cfg,best=cand,loss
    np.savez_compressed(ROOT/"predictions"/(prefix+"-dev.npz"), **archive)
    save_model(prefix+"-dev",params)
    return cfg,trace
