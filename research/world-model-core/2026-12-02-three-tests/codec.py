"""Separate source reconstruction, displacement readout and transition on frozen real checkpoints."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def fit(x, y, penalty=.12):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    a, b = x.mean(0), y.mean(0)
    xx = x - a
    weight = max(np.sum(xx * xx) / max(1, min(xx.shape)), 1e-8) * penalty
    coef = np.linalg.solve(xx.T @ xx + weight * np.eye(xx.shape[1]), xx.T @ (y - b))
    return lambda q: b + (q - a) @ coef


def metrics(pred, true, groups):
    e = np.linalg.norm(pred - true, axis=-1) / np.sqrt(true.shape[-1])
    return {str(g): e[groups == g].mean(0).tolist() for g in np.unique(groups)}


def estimate(file, name, seed):
    prefix = name + "_"
    x = file[prefix + "x"].astype(float)
    role, groups, hours = (file[prefix + k] for k in ("split", "group", "hours"))
    tr = role == "train"
    w = lambda k: file[f"{name}_{seed}_{k}"].astype(float)
    mu, ew, dw = w("center"), w("encoder.weight"), w("decoder.weight")
    def decode(z, j):
        return mu[j] + z @ dw.T + w("decoder.bias")
    z = ((x-mu) @ ew.T-w("zmean"))/w("zscale")
    def step(q, h):
        inp = np.column_stack([q, np.full(len(q), np.log1p(float(h))/6)])
        return q + (inp @ w("change.weight").T + w("change.bias")) / (1 + np.exp(-w("gain")))
    t = x.shape[1]
    pairs = [(i,j) for i in range(t) for j in range(i+1,t)]
    dest = [j for i,j in pairs]
    orig = [i for i,j in pairs]
    one = np.array([j-i == 1 for i,j in pairs])
    free = np.array([i == 0 for i,j in pairs])
    rec = np.stack([decode(z[:,i],i) for i in range(t)],1)
    tru = x[:,dest]
    source_residual = x[:,orig]-rec[:,orig]
    base = {}
    for i in range(t-1):
        q = z[:,i]
        for j in range(i+1,t):
            q = step(q,hours[j-1])
            base[i,j] = q
    pool = fit(z[tr].reshape(-1,z.shape[-1]), (x[tr]-mu).reshape(-1,x.shape[-1]))
    dec = [fit(z[tr,i], x[tr,i]) for i in range(t)]
    dyn = [fit(z[tr,i],z[tr,i+1]) for i in range(t-1)]
    def stack(fun):
        return np.stack([fun(i,j) for i,j in pairs],axis=1)
    raw = stack(lambda i,j: decode(base[i,j],j))
    residual = source_residual[tr]
    gain = np.clip(np.sum((tru[tr]-raw[tr])*residual) / max(1e-14,np.sum(residual**2)),0,1)
    def fresh(i,j):
        v = z[:,i]
        for k in range(i,j):
            v = dyn[k](v)
        return dec[j](v)
    pred = {
        "R1":raw, "R2":raw+source_residual, "R3":raw+gain*source_residual,
        "R4":stack(lambda i,j: mu[j]+pool(base[i,j])),
        "R5":stack(lambda i,j: x[:,i]+mu[j]-mu[i]+pool(base[i,j])-pool(z[:,i])),
        "R6":stack(lambda i,j: dec[j](base[i,j])),
        "R7":stack(lambda i,j: x[:,i]+fit(base[i,j][tr]-z[tr,i], x[tr,j]-x[tr,i])(base[i,j]-z[:,i])),
        "R8":stack(lambda i,j: fit(base[i,j][tr], x[tr,j])(base[i,j])),
        "R9":stack(fresh),
        "ridge_end":stack(lambda i,j: fit(x[tr,i],x[tr,j])(x[:,i])),
        "ridge_change":stack(lambda i,j: x[:,i]+fit(x[tr,i],x[tr,j]-x[tr,i])(x[:,i])),
        "true_latent_original":rec[:,dest],
        "true_latent_calibrated":stack(lambda i,j: dec[j](z[:,j])),
        "native_abs":stack(lambda i,j: file[f"{name}_native_{i}_{j}"]),
        "native_src_plus_change":stack(lambda i,j: x[:,i]+file[f"{name}_native_{i}_{j}"]-file[f"{name}_native_{i}_{i}"]),
    }
    def summarize(values, partition):
        mask = role == partition
        by = metrics(values[mask],tru[mask],groups[mask])
        arr = np.asarray(list(by.values()))
        return dict(score=float((arr[:,one].mean()+arr[:,free].mean())/2), one=float(arr[:,one].mean()),
                    open=float(arr[:,free].mean()), final=float(arr[:,free][:,-1].mean()), by_group=by)
    def quality(a,b):
        return float(np.mean(list(metrics(a,b,groups[role=="test"]).values())))
    held = role=="test"
    er = rec[:,orig]-x[:,orig]
    ed = raw-rec[:,orig]-(tru-x[:,orig])
    assert abs((raw-tru)-(er+ed)).max()<1e-12
    diag = dict(source_reconstruction=quality(rec[held],x[held]),
                calibrated_reconstruction=quality(np.stack([dec[i](z[:,i]) for i in range(t)],1)[held],x[held]),
                source_anchored_reconstruction=0.0, train_residual_gain=float(gain),
                native_reconstruction=quality(np.stack([file[f"{name}_native_{i}_{i}"] for i in range(t)],1)[held],x[held]),
                displacement_rmse=quality(ed[held],np.zeros_like(ed[held])),
                error_cross_term=float(2*(er[held]*ed[held]).mean()),
                source_mse=float(np.mean(er[held]**2)), displacement_mse=float(np.mean(ed[held]**2)),
                endpoint_mse=float(np.mean((raw[held]-tru[held])**2)))
    return locals()


def main():
    with np.load(ROOT/"development-panels.npz") as f:
        runs={(n,s):estimate(f,n,s) for n in ("Cuomo","Jerber") for s in (19,43)}
    def score(k):
        return np.mean([v["summarize"](v["pred"][k],"dev")["score"]/
                        v["summarize"](v["pred"]["R1"],"dev")["score"] for v in runs.values()])
    direct=min(("ridge_end","ridge_change"),key=score)
    candidates=[f"R{i}" for i in range(1,10)]
    parent=min(candidates,key=score)
    for v in runs.values():
        v["pred"]["R10"]=(v["pred"][parent]+v["pred"][direct])/2
    candidates.append("R10")
    winner=min(candidates,key=score)
    out=dict(development={k:float(score(k)) for k in candidates+["ridge_end","ridge_change"]},
             chosen=winner, blend_parent=parent, blend_direct=direct, results={})
    arrays={}
    for (n,s),v in runs.items():
        key=f"{n}_{s}"
        out["results"][key]=dict(diagnostics=v["diag"],scores={k:v["summarize"](p,"test") for k,p in v["pred"].items()})
        arrays[key+"_pairs"]=v["pairs"]
        arrays[key+"_group"]=v["groups"][v["held"]]
        arrays[key+"_truth"]=v["tru"][v["held"]]
        for k,p in v["pred"].items():
            arrays[key+"_"+k]=p[v["held"]]
    np.savez_compressed(ROOT/"codec-pred.npz",**arrays)
    (ROOT/"codec.json").write_text(json.dumps(out,indent=2))
    print("codec development",out["development"],"chosen",winner,flush=True)


if __name__=="__main__":
    main()
