"""Run fixed RNA/ATAC/motif/latent-progress experiments on real held-out endpoints."""
import hashlib
import json
import os
import platform
import socket
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from clock_head import learn, prepare

HERE = Path(__file__).resolve().parent
LAM = (.03, .1, .3, 1., 3.)


def ridge(x, y, penalty):
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x-mx, y-my
    if xc.shape[1] <= len(x):
        w = np.linalg.solve(xc.T@xc + penalty*np.eye(xc.shape[1]), xc.T@yc)
    else:
        w = xc.T @ np.linalg.solve(xc@xc.T + penalty*np.eye(len(x)), yc)
    return lambda q: my + (q-mx)@w


def standard(x):
    center, scale = x.mean(0), np.maximum(.05, x.std(0))
    return lambda q: (q-center)/scale


def pcs(x, k):
    z = standard(x)
    basis = np.linalg.svd(z(x),full_matrices=False)[2][:k].T
    std = standard(z(x) @ basis)
    return lambda q: std(z(q)@basis)


def progress(train, labels, genes):
    model = learn(prepare(train,genes),train,labels,3)
    def features(q):
        mu, var, _, _ = model(q)
        return np.column_stack([mu, var])
    fit = features(train)
    center, scale = fit.mean(0), np.maximum(1e-5,fit.std(0))
    return lambda q: (features(q)-center)/scale, model


def costs(first, second):
    d = cdist(first, second, "sqeuclidean")
    return d / max(1e-9,np.median(d))


def coupling(d):
    kernel = np.exp(-np.minimum(d/.35, 100))
    m,n = kernel.shape
    v = np.ones(n)
    for _ in range(120):
        u = 1/(m*(kernel@v))
        v = 1/(n*(u@kernel))
    p = u[:,None]*kernel*v
    assert max(np.max(abs(p.sum(1)*m-1)),np.max(abs(p.sum(0)*n-1))) < 1e-4
    return p*m


def sctie():
    with np.load(HERE/"sctie.npz") as f:
        x, a, group, gene, bars = (f[k] for k in ("x","a","group","gene","barcode"))
    with np.load(HERE/"motif.npz") as f:
        assert np.array_equal(bars,f["barcode"])
        motif = f["a"]
    x = x.astype(float)
    train = np.isin(group,["2-1","2-2","4-1"])
    rx = pcs(x[train],16)
    tf, clock = progress(x[train],np.where(group[train]=="4-1",.8,.2),gene)
    reference = {g:x[group==g] for g in np.unique(group)}
    truths = np.stack([np.stack([reference[g].mean(0),reference[g].std(0)]) for g in ["6-1","6-2"]])
    preds, names, all_scores = {}, [], []
    def record(seed, label, q4, q2):
        if label not in names:
            names.append(label)
        sm = np.stack([np.stack([q.mean(0),q.std(0)]) for q in [q4,q2]])
        preds[f"s{seed}_{label}"] = sm
        err = np.sqrt(((sm[:,None]-truths[None])**2).mean(-1))
        all_scores.append({"seed":seed,"arm":label,"rmse":err.tolist()})
    for seed in [7,29,97]:
        rng = np.random.default_rng(seed)
        source = np.concatenate([rng.choice(np.flatnonzero(group==g),192,replace=False) for g in ["2-1","2-2"]])
        dest = rng.choice(np.flatnonzero(group=="4-1"),384,replace=False)
        q4, q2 = x[group=="4-2"], x[group=="2-3"]
        record(seed,"persistence",q4,q2)
        av = x[group=="4-1"].mean(0)-.5*(x[group=="2-1"].mean(0)+x[group=="2-2"].mean(0))
        record(seed,"full_group_drift",q4+av,q2+2*av)
        record(seed,"last_train_day",reference["4-1"],reference["4-1"])
        dx = costs(rx(x[source]),rx(x[dest]))
        for modality, data in [("rna",None),("bin",a),("motif",motif)]:
            for shuffled in ([False] if data is None else [False,True]):
                aux = None if data is None else data.astype(float).copy()
                if shuffled:
                    perm = np.random.default_rng(seed+901)
                    for g in np.unique(group):
                        if g.startswith("6-"):
                            continue
                        rows = np.flatnonzero(group==g)
                        aux[rows] = aux[perm.permutation(rows)]
                pa = None if aux is None else pcs(aux[train],8)
                dist = dx if aux is None else .5*(dx+costs(pa(aux[source]),pa(aux[dest])))
                p = coupling(dist)
                delta = p@x[dest]-x[source]
                if aux is not None:
                    delta = np.column_stack([delta,p@aux[dest]-aux[source]])
                for use_aux in ([False] if aux is None else [False,True]):
                    for use_tau in [False,True]:
                        def design(q,m):
                            parts = [rx(q)/4.]
                            if use_aux:
                                parts.append(pa(m)/np.sqrt(8.))
                            if use_tau:
                                parts.append(.25*tf(q)/np.sqrt(2.))
                            return np.column_stack(parts)
                        head = ridge(design(x[source],None if aux is None else aux[source]),delta,.5*len(source))
                        def rollout(mask,n):
                            q = x[mask].copy()
                            m = None if not use_aux else aux[mask].copy()
                            for _ in range(n):
                                change = head(design(q,m))
                                q += change[:,:x.shape[1]]
                                if use_aux:
                                    m += change[:,x.shape[1]:]
                            return q
                        tags = [modality]
                        if aux is not None:
                            tags.append("observed" if use_aux else "train")
                        if shuffled:
                            tags.append("shuffle")
                        if use_tau:
                            tags.append("tau")
                        record(seed,"_".join(tags),rollout(group=="4-2",1),rollout(group=="2-3",2))
    np.savez_compressed(HERE/"sctie_predictions.npz",truth=truths,**preds)
    stage = {k:float(clock(reference[k])[0].mean()) for k in ["2-3","4-2","6-1","6-2"]}
    return {"axes":["path:D4-D6,D2-D4-D6","target:6-1,6-2","readout:mean,std"],
            "n":{g:len(v) for g,v in reference.items()},"stage_diagnostic_post_scoring":stage,
            "scores":all_scores}


def human(name):
    with np.load(HERE/f"{name}.npz") as f:
        y, unit, gene = f["mean"].astype(float),f["unit"],f["gene"]
        ok = np.isfinite(y).all((1,2)) & (f["cells" if name=="cuomo" else "counts"]>=10).all(1)
        if name=="cuomo":
            ids = f["experiment"]
            available,test = ok&(f["split"]=="train"),ok&(f["split"]=="test")
            sorted_ids = sorted(set(ids[available]),key=lambda g:hashlib.sha256(g.encode()).digest())
            val = available&np.isin(ids,sorted_ids[:3])
            days = np.array([0.,1.,2.,3.])
        else:
            ids = f["donor"]
            test = ok&(unit=="pool1")
            available = ok&(unit=="pool10")&~np.isin(ids,ids[test])
            val = available&np.array([hashlib.sha256(g.encode()).digest()[0]<52 for g in ids])
            days = np.array([11.,30.,52.])
    fit = available&~val
    assert not set(ids[fit])&set(ids[test])
    n,k,p = y[fit].shape
    xref = y[fit].reshape(-1,p)
    labels = np.tile(.1+.8*(days-days[0])/(days[-1]-days[0]),n)
    tf, clock = progress(xref,labels,gene)
    z = standard(xref)
    proj = np.random.default_rng(573).standard_normal((p,2))/np.sqrt(p)
    def random2(q):
        return np.tanh(z(q)@proj)
    rngstd = standard(random2(xref))
    def features(q, arm):
        first = z(q)/np.sqrt(p)
        if arm=="tau":
            return np.column_stack([first,.25*tf(q)/np.sqrt(2)])
        if arm=="random":
            return np.column_stack([first,.25*rngstd(random2(q))/np.sqrt(2)])
        return first
    def forecast(mask, arm, lam):
        q0 = y[mask,0].copy()
        q = q0
        out = []
        for j in range(k-1):
            if arm=="stage_mean":
                q = np.repeat(y[fit,j+1].mean(0)[None],len(q),axis=0)
            elif arm=="persistence":
                q = q0
            elif arm=="direct":
                h = ridge(features(y[fit,0],arm),y[fit,j+1],lam)
                q = h(features(q0,arm))
            else:
                h = ridge(features(y[fit,j],arm),y[fit,j+1],lam)
                q = h(features(q,arm))
            out.append(q)
        return np.stack(out,axis=1)
    def score(pred, group, truth):
        err = np.sqrt(((pred-truth)**2).mean(-1))
        by = {str(g):err[group==g].mean(0).tolist() for g in np.unique(group)}
        return np.array(list(by.values())).mean(0), by
    truth = y[test,1:]
    preds, results = {}, {}
    for arm in ["stage_mean","persistence","rna","tau","random","direct"]:
        candidates = LAM if arm not in ["stage_mean","persistence"] else [1.]
        l = min(candidates,key=lambda c:score(forecast(val,arm,c),ids[val],y[val,1:])[0].mean())
        pred = forecast(test,arm,l)
        overall, groups = score(pred,ids[test],truth)
        results[arm] = {"lambda":l,"macro":overall.tolist(),"by_group":groups}
        preds[arm] = pred
    test_clock = clock(y[test])[0]
    np.savez_compressed(HERE/f"{name}_predictions.npz", ids=ids[test], truth=truth, **preds)
    return {"days":days.tolist(),"n_fit":n,"n_dev":int(val.sum()),"n_test":int(test.sum()),
        "test_groups":sorted(set(ids[test])),"paired_stage_concordance":float(np.mean(
        [np.mean(test_clock[:,i]<test_clock[:,j]) for i in range(k) for j in range(i+1,k)])),"scores":results}


if __name__ == "__main__":
    os.chdir(HERE)
    sha = lambda name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    result = {"host":socket.gethostname(),"python":platform.python_version(),"numpy":np.__version__,
        "sha256":{k:sha(k) for k in ["run.py","PROTOCOL.md","clock_head.py","motif.npz","sctie.npz","cuomo.npz","jerber.npz"]}}
    for name in ["cuomo","jerber","sctie"]:
        result[name] = sctie() if name=="sctie" else human(name)
        print(name,"complete",flush=True)
    (HERE/"scores.json").write_text(json.dumps(result,indent=2))
