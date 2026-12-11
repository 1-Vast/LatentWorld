"""Score a single observed sister in one physical sample against another sample."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from forecast import candidates, fitted


PANELS = Path("/root/autodl-tmp/lcw_origin_information50_20261203/panels")


def load(panel):
    if panel == "CellTag":
        data = np.load(PANELS / "CellTag.npz")
        a, b = data["rep"].transpose(1, 0, 2)
        keep = (a.sum(1) > 0) & (b.sum(1) > 0)
        return tuple(v[keep] for v in (data["x"], a, b, data["group"], data["split"]))
    g, m = [np.load(PANELS / (s + "-csf.npz")) for s in ("G", "M")]
    ids, i, j = np.intersect1d(g["group"], m["group"], return_indices=True)
    assert np.array_equal(g["classes"], m["classes"])
    np.testing.assert_array_equal(g["split"][i], m["split"][j])
    np.testing.assert_allclose(g["x"][i], m["x"][j])
    return g["x"][i], g["y"][i], m["y"][j], ids, g["split"][i]


def normalize(x):
    return x / np.maximum(x.sum(-1, keepdims=True), 1e-30)


def ipf(p, q, base):
    table = np.broadcast_to(base, (len(p), p.shape[1], q.shape[1])).copy()
    for _ in range(500):
        table *= (p / np.maximum(table.sum(2), 1e-30))[:, :, None]
        table *= (q / np.maximum(table.sum(1), 1e-30))[:, None, :]
        if np.max(np.abs(table.sum(2)-p)) < 1e-9:
            break
    assert np.max(np.abs(table.sum(2)-p)) < 2e-4
    return table


def conditional_loss(joint, pred):
    return -(joint * np.log(np.maximum(normalize(pred), 1e-14))).sum((1, 2))


def scores(x, joint, tr, va, p, q):
    train = joint[tr]
    base = train.mean(0)
    pi, qi = base.sum(1), base.sum(0)
    simple = np.outer(pi + 1e-5, qi + 1e-5)
    table = base + 0.0001 * simple
    available = np.broadcast_to(q[:, None, :], (len(q), len(pi), len(qi)))
    yield "RNA only", "frozen", available
    yield "sister only", "raw", table[None] + np.zeros((len(q), 1, 1))
    for lam in (.02, .1, .3, .6, 1):
        cond = normalize(table)
        yield "conditional shrinkage", str(lam), lam * cond + (1-lam)*available
        # Conditional log-odds relative to population target prevalence.
        yield "fixed empirical odds", str(lam), available * (cond/(qi+1e-10))**lam
        base_s = (1-lam)*simple + lam*table
        yield "marginal-balanced coupling", str(lam), ipf(p, q, base_s)
    for rho in (1., 2., 4., 10., 30., 100.):
        yield "single association", str(rho), ipf(p, q, 1+(rho-1)*np.eye(len(qi)))
    # Direct joint regression may produce the conditional or be calibrated to
    # both RNA marginals. Selection covers the same linear and RBF model family.
    for key, estimate in candidates(x, joint, tr, va).items():
        yield "direct joint", key, estimate
        if key.endswith("-0.25") or key.startswith("neighbor"):
            yield "balanced direct joint", key, ipf(p, q, estimate + 1e-8)
    # Local regression directly on the observed sister class. Each clone
    # contributes its observed class frequencies, regardless of clone size.
    xx = (x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-4)
    square = cdist(xx[va], xx[tr], "sqeuclidean")
    scale = max(np.median(cdist(xx[tr], xx[tr], "sqeuclidean")), 1e-8)
    for width in (.125,.5,2):
        weights = np.exp(-(square-square.min(1,keepdims=True))/(scale*width))
        local = (normalize(weights)@train.reshape(len(tr),-1)).reshape(len(va),len(pi),len(qi))
        for shrink in (.03,.2,.6):
            yield "RNA plus sister local direct", f"{width}.{shrink}", (1-shrink)*local+shrink*table


def run(panel):
    x, a, b, ids, split = load(panel)
    a, b = normalize(a), normalize(b)
    tr = np.flatnonzero(split!="test")
    te = np.flatnonzero(split=="test")
    h = np.array([int(hashlib.sha256(("two-arms-"+str(g)).encode()).hexdigest()[:12],16)%4 for g in ids])
    folds = [(tr[h[tr]!=i],tr[h[tr]==i]) for i in range(4)]
    loss_by_direction = []
    recording = {"test_ids":ids[te]}
    selected = []
    for direction, (a0,b0) in enumerate(((a,b),(b,a))):
        joint = a0[:,:,None]*b0[:,None,:]
        totals = {}
        def marginal(u,v):
            inner = [(u[h[u]!=k],u[h[u]==k]) for k in np.unique(h[u])]
            return [fitted(x,t,u,v,inner)[2] for t in (a0,b0)]
        for u,v in folds:
            p,q = marginal(u,v)
            for family, key, est in scores(x,joint,u,v,p,q):
                model = (family,key)
                totals[model] = totals.get(model,0) + conditional_loss(joint[v],est).sum()
        chosen = {f:min((k for g,k in totals if f==g),key=lambda k:totals[f,k]) for f,_ in totals}
        p,q = marginal(tr,te)
        record = {}
        for f,k,est in scores(x,joint,tr,te,p,q):
            if k==chosen[f]:
                record[f] = conditional_loss(joint[te],est)
                recording[f"{direction}-{f}"] = normalize(est)
        recording[f"truth-{direction}"] = joint[te]
        loss_by_direction.append(record)
        selected.append(chosen)
    both = {f:(loss_by_direction[0][f]+loss_by_direction[1][f])/2 for f in loss_by_direction[0]}
    rng = np.random.default_rng(1029)
    boot = rng.integers(0,len(te),(10000,len(te)))
    delta = {f:np.quantile((both["marginal-balanced coupling"]-s)[boot].mean(1),[.025,.975]).tolist() for f,s in both.items()}
    np.savez_compressed(panel+"-conditionals.npz",**recording)
    return {"train":len(tr),"test":len(te),"means":{f:float(s.mean()) for f,s in both.items()},"candidate_difference_interval":delta,"chosen":selected}


if __name__=="__main__":
    for name in ("LARRY","CellTag"):
        results=run(name)
        Path(name+"-summary.json").write_text(json.dumps(results,indent=2))
        print(name,results["test"],results["means"],flush=True)
