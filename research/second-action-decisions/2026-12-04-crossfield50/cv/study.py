"""Lineage-held-out measured-midpoint readouts with named future-test coordinates."""
import json
import os
import pickle
import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np


BASE = Path("/root/autodl-tmp")
OLD = BASE / "lcw_stage2_amplitude50_20261204"
FAMILIES = ("direct", "pca", "random", "energy", "diverse", "replica")
CONFIGS = (("linear", 0.1), ("linear", 1.), ("linear", 10.),
           ("rbf", 0.1), ("rbf", 1.), ("rbf", 10.))


def load(name):
    if name == "CHLA9":
        path = BASE / "lcw_stage2_direction100_20261204/raw/chla.pkl"
        with path.open("rb") as f:
            e = pickle.load(f)
        ix = np.flatnonzero(e.paired)
        return SimpleNamespace(x=e.start[ix], m=e.mid[ix], rep=e.reps["low"][ix],
                               g=np.asarray(e.ids)[ix], t=np.asarray(e.stage)[ix], actions=e.acts["low"])
    sys.path.insert(0, str(OLD))
    cwd = Path.cwd()
    try:
        os.chdir(OLD)
        from data import ewing
        d = ewing()[0]
    finally:
        os.chdir(cwd)
    return SimpleNamespace(x=d.start, m=d.middle, rep=d.all_doses[:, 3], g=d.ids, t=d.context,
                           actions=list(d.acts))


def center(x):
    return x - x.mean(axis=1, keepdims=True)


def by_stage(x, levels, indices, times):
    means = {t: x[indices[levels[indices] == t]].mean(0) for t in np.unique(levels[indices])}
    return np.stack([means[t] for t in times])


def queries(d, train, test):
    return np.array([(i, j) for i in test for j in test if d.g[i] != d.g[j]
                     and d.t[i] == d.t[j] and d.t[i] in d.t[train]], dtype=int).reshape(-1, 2)


def gram(d, tr, i, j):
    """Frozen RNA features; all three rules receive the same start, mid and change."""
    stages = np.concatenate((d.t[tr], d.t[i], d.t[i]))
    count = len(tr)
    full = 0.
    cross = 0.
    diag = 0.
    for v, vq in ((d.x, d.x[i]), (d.m, d.m[i]), (d.m-d.x, d.m[i]-d.x[i])):
        if v is d.x:
            swapped = vq
        elif v is d.m:
            swapped = d.x[i] + d.m[j]-d.x[j]
        else:
            swapped = d.m[j]-d.x[j]
        arr = np.concatenate((v[tr], vq, swapped)).astype(float)
        means = by_stage(v, d.t, tr, stages)
        arr -= means
        arr /= np.maximum(v[tr].std(0), .2)
        norm = max(np.mean(np.sum(arr[:count]**2, axis=1)), 1e-8)
        full += arr[:count] @ arr[:count].T / norm
        cross += arr[count:] @ arr[:count].T / norm
        diag += np.sum(arr[count:]**2, axis=1) / norm
    return full/3, cross/3, diag/3


def kernel_weights(matrices, mode, lam):
    k, c, d = matrices
    if mode == "rbf":
        dist = np.maximum(k.diagonal()[:, None] + k.diagonal() - 2*k, 0)
        width = max(float(np.median(dist[np.triu_indices_from(dist, 1)])), 1e-7)
        qdist = np.maximum(d[:, None] + k.diagonal() - 2*c, 0)
        k = np.exp(-dist/width)
        c = np.exp(-qdist/width)
    return np.linalg.solve(k + max(np.trace(k)/len(k), 1e-7)*lam*np.eye(len(k)), c.T).T


def probes(target, edges, kind, rank):
    # (training source, pair, technical repeat); stage averages already removed.
    p, q = edges.T
    differences = target[:, p]-target[:, q]
    mean = differences.mean(2)
    energy = np.sum(mean**2, axis=0)
    if kind == "random":
        return np.random.default_rng(3720).permutation(len(edges))[:rank]
    if kind == "energy":
        return np.argsort(-energy, kind="stable")[:rank]
    work = differences.copy()
    chosen = []
    for _ in range(rank):
        if kind == "replica":
            priority = (work.sum(2)**2 - (work**2).sum(2)).sum(0)/6
        else:
            priority = (work.mean(2)**2).sum(0)
        priority[chosen] = -np.inf
        q = int(np.argmax(priority))
        if priority[q] <= 1e-10:
            break
        chosen.append(q)
        v = work[:, q].mean(1)
        v /= np.linalg.norm(v)
        for r in range(work.shape[2]):
            work[:, :, r] -= np.outer(v, v @ work[:, :, r])
    return np.array(chosen, int)


def decoder(target, pairs):
    # The coordinates of one technical reading predict the other two readings.
    a, b = pairs.T
    z = target[:, a] - target[:, b]
    rows = np.concatenate([z[:, :, r] for r in range(3)])
    cols = np.concatenate([(target.sum(2)-target[:, :, r])/2 for r in range(3)])
    k = rows.T @ rows
    return np.linalg.solve(k+max(np.trace(k)/max(len(k), 1), 1e-8)*.05*np.eye(len(k)), rows.T@cols)


def fit(d, tr, pairs):
    i, j = pairs.T
    rep = np.asarray(d.rep, float)
    base = by_stage(rep.mean(2), d.t, tr, d.t[i])
    resid = center(rep[tr]-by_stage(rep, d.t, tr, d.t[tr]))
    y = resid.mean(2)
    matrices = gram(d, tr, i, j)
    weights = [kernel_weights(matrices, *c) for c in CONFIGS]
    a = y.shape[1]
    edges = np.array(list(combinations(range(a), 2)))
    _, singular, vt = np.linalg.svd(y, full_matrices=False)
    rank = min(3, np.count_nonzero(singular > 1e-9))
    transforms = {"direct":np.eye(a), "pca":vt[:rank].T @ vt[:rank]}
    pick = {}
    dec = {}
    for fam in FAMILIES[2:]:
        p = edges[probes(resid, edges, fam, rank)]
        h = np.eye(a)[:, p[:, 0]]-np.eye(a)[:, p[:, 1]]
        reg = decoder(resid, p)
        transforms[fam] = h @ reg
        pick[fam] = p
        dec[fam] = reg
    pred = {f:np.stack([w@y@z for w in weights]) for f,z in transforms.items()}
    return pred, base, dict(pick=pick, decoder=dec, kernel=np.stack(weights), transforms=transforms,
                            y=y, rank=rank, train=tr, test_pairs=pairs)


def configurations(d, tr):
    # Train only: leave two where at least two cultures remain, else no tuning.
    ids = np.unique(d.g[tr])
    if len(ids) < 4:
        return {f:1 for f in FAMILIES}
    errors = {f:np.zeros(len(CONFIGS)) for f in FAMILIES}
    for hold in combinations(ids, 2):
        mask = np.isin(d.g[tr], hold)
        learn, test = tr[~mask], tr[mask]
        pairs = queries(d, learn, test)
        if not len(pairs):
            continue
        i,j = pairs.T
        pr, _, _ = fit(d, learn, pairs)
        actual = center(d.rep.mean(2)[i] - d.rep.mean(2)[j])
        rev = {tuple(p):h for h,p in enumerate(pairs)}
        other = [rev[v,u] for u,v in pairs]
        for f,v in pr.items():
            own = v[:, :len(i)]
            errors[f] += ((own - own[:, other] - actual)**2).mean((1,2))
    return {f:int(np.argmin(t)) for f,t in errors.items()}


def forecasts(d, root):
    records = []
    for fold,hold in enumerate(combinations(np.unique(d.g), 2)):
        mask = np.isin(d.g, hold)
        tr = np.flatnonzero(~mask)
        pairs = queries(d,tr,np.flatnonzero(mask))
        if not len(pairs):
            continue
        idx = configurations(d,tr)
        pr,base,model = fit(d,tr,pairs)
        model["config"] = idx
        with (root / f"fold-{fold}.pkl").open("wb") as f:
            pickle.dump(model,f)
        i,j = pairs.T; n=len(i)
        out = dict(common=base)
        for method in FAMILIES:
            pred=pr[method][idx[method]]
            out[method]=base+pred[:n]
            out[method+"_swap"]=base+pred[n:]
        # Explicit named observation at decision time, rotating one replicate for input.
        oracle=[]
        anchors=model["pick"]["replica"]
        a,b=anchors.T
        context=by_stage(d.rep,d.t,tr,d.t[i])
        for r in range(3):
            measured=(d.rep[i]-context)[:,:,r]
            oracle.append(base+(measured[:,a]-measured[:,b])@model["decoder"]["replica"])
        untouched=np.ones(d.rep.shape[1],bool)
        untouched[np.unique(anchors)]=False
        records.append(dict(i=i,j=j,fold=np.full(n,fold),unprobed=np.tile(untouched,(n,1)),
                            extra=np.stack(oracle,axis=1),**out))
    return {k:np.concatenate([row[k] for row in records]) for k in records[0]}


def summarize(d, rec):
    i,j=rec["i"],rec["j"]
    rev={(f,int(u),int(v)):h for h,(f,u,v) in enumerate(zip(rec["fold"],i,j))}
    other=[rev[f,int(v),int(u)] for f,u,v in zip(rec["fold"],i,j)]
    rep=d.rep[i]; y=rep.mean(2)
    ids=d.g[i]
    menu=np.unique(i)
    def equal(x):
        return {str(g):float(np.mean([x[i==v].mean() for v in menu if d.g[v]==g])) for g in np.unique(ids)}
    def regret(y,p):
        w=np.isclose(p,p.max(1)[:,None],rtol=0,atol=1e-10)
        return y.max(1)-(y*w).sum(1)/w.sum(1)
    best=rep.argmax(1)
    stable=(best==best[:,:1]).all(1)&((np.isclose(rep,rep.max(1,keepdims=True),rtol=0,atol=1e-10)).sum(1)==1).all(1)
    flip=stable&stable[other]&(best[:,0]!=best[other,0])&(i<j)
    ix=np.flatnonzero(flip)
    effects=center(y-y[other])
    out={}
    for name,p in rec.items():
        if name in ("i","j","fold","unprobed","extra"):continue
        e=center(p-p[other])-effects
        # All unordered within-menu action differences, analytical mean square.
        ms=2*p.shape[1]/(p.shape[1]-1)*np.mean(e**2,axis=1)
        gr=equal(regret(y,p)); ge=equal(ms)
        a,b=best[ix,0],best[np.asarray(other)[ix],0]
        m=p[ix,a]-p[ix,b]; q=p[np.asarray(other)[ix],b]-p[np.asarray(other)[ix],a]
        out[name]=dict(rmse=float(np.sqrt(np.mean(list(ge.values())))),regret=float(np.mean(list(gr.values()))),
                       strict=int(((m>1e-10)&(q>1e-10)).sum()),cases=len(ix),
                       per_source_regret=gr,per_source_mse=ge)
    oracle={}
    for name in ("common","direct","replica","extra"):
        mse=[]
        for r in range(3):
            z=(rep.sum(2)-rep[:,:,r])/2
            pred=rec["extra"][:,r] if name=="extra" else rec[name]
            shift=(pred-pred[other])-(z-z[other])
            a=rec["unprobed"].sum(1)
            avg=(shift*rec["unprobed"]).sum(1)/a
            ms=2*((shift-avg[:,None])**2*rec["unprobed"]).sum(1)/(a-1)
            mse.append(ms)
        oracle[name]=float(np.sqrt(np.mean(list(equal(np.mean(mse,axis=0)).values()))))
    candidate=out["replica"]
    passed=all(candidate["rmse"]<out[m]["rmse"] and candidate["regret"]<out[m]["regret"]
               and candidate["strict"]>out[m]["strict"] for m in ("common","direct","replica_swap"))
    return dict(methods=out,unprobed_RMSE=oracle,passed=passed,origins=len(np.unique(ids)),
                menu_rows=len(menu),paired_fold_entries=len(i),actions=len(d.actions))


if __name__=="__main__":
    name, out=sys.argv[1:3]
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    data=load(name)
    assert np.isfinite(data.rep).all()
    rec=forecasts(data,root)
    np.savez_compressed(root/"predictions.npz",**rec)
    report=summarize(data,rec)
    (root/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(name,[(k,round(v["rmse"],6),round(v["regret"],6),v["strict"]) for k,v in report["methods"].items()],report["unprobed_RMSE"],flush=True)
