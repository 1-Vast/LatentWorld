"""Disentangle readout restriction and state compression on real sister branches."""

import argparse
from collections import defaultdict
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from barcode_state import ACTIONS, inputs
from cross_assay import (keys, main_folds, observations, state_for_fold,
                         within)
from verify_wm import hashfile, raw_tables


PAIRS = tuple(combinations(range(3), 2))
ALPHAS = np.array([.0005, .005, .05, .5])
WIDTHS = (0., .5, 1., 2.)
METHODS = ("gdna", "state", "flow_difference", "state_and_null", "raw16", "static7", "query7", "query7_arm_held")


def group_weight(p):
    names, ii, n = np.unique(p, return_inverse=True, return_counts=True)
    return 1./(n[ii]*len(names))


def axis_frame(raw, prefix, pool, actual, pairs):
    xx = raw[pool]
    label = prefix[pool]
    w = group_weight(label)
    mu = w@xx
    centered = within(xx, label)
    scale = np.sqrt(w@centered**2).clip(.05)
    u = centered/scale
    cov = u.T@(w[:,None]*u)
    vals, eig = np.linalg.eigh(cov+.05*np.eye(16))
    invroot = (eig/np.sqrt(vals))@eig.T
    response_cov = []
    for a,b in pairs:
        available = np.isfinite(actual[pool,a]) & np.isfinite(actual[pool,b])
        y = actual[pool,a][available]-actual[pool,b][available]
        labels = label[available]
        if len(y) < 8:
            continue
        common = group_weight(labels)
        xx = within(u[available], labels)
        dy = within(y, labels)
        response_cov.append(xx.T@(common*dy)/max(np.sqrt(common@dy**2),1e-8))
    if response_cov:
        mat = np.column_stack(response_cov)
        left, sing, _ = np.linalg.svd(invroot@mat,full_matrices=False)
        n = int((sing > 1e-8).sum())
        driven = np.linalg.qr(invroot@left[:,:n])[0]
    else:
        n = 0
        driven = np.zeros((16,0))
    rest = np.eye(16)-driven@driven.T
    _, v = np.linalg.eigh(rest@cov@rest)
    basis = np.column_stack((driven,v[:,::-1][:,:7-n]))
    np.testing.assert_allclose(basis.T@basis,np.eye(7),atol=1e-8,rtol=0.)
    return ((raw-mu)/scale)@basis, n


def kernel_transforms(x, prefixes, yt, train, test):
    r, q = x[train], x[test]
    p = prefixes[train]
    w = group_weight(p)
    mu = w@r
    sd = np.sqrt(w@within(r,p)**2).clip(.02)
    weights = np.r_[np.full(3,1./np.sqrt(3.)),
                    np.full(x.shape[1]-3, 1./np.sqrt(max(x.shape[1]-3,1)))]
    r = (r-mu)/sd*weights
    q = (q-mu)/sd*weights
    y = within(yt[train],p)
    projector = np.eye(len(p))
    for value in np.unique(p):
        i = np.flatnonzero(p == value)
        projector[np.ix_(i,i)] -= 1./len(i)
    root = np.sqrt(w)
    maps = projector*root[None,:]
    d_train, d_test = cdist(r,r,"sqeuclidean"), cdist(q,r,"sqeuclidean")
    pred, dfs = [], []
    for width in WIDTHS:
        k = (r@r.T) if width == 0. else np.exp(-d_train/(2*width**2))
        p_cross = (q@r.T) if width == 0. else np.exp(-d_test/(2*width**2))
        value, u = np.linalg.eigh(maps.T@k@maps)
        value = value.clip(0.)
        scores = ((p_cross@maps)@u)@((u.T@(root*y))[:,None]/(value[:,None]+ALPHAS))
        pred.append(scores)
        dfs.append(np.sum(value[:,None]/(value[:,None]+ALPHAS),axis=0))
    return np.concatenate(pred,axis=1), np.concatenate(dfs)


def holdouts(prefix, fold, valid, p, k, scope):
    pool = fold != k
    if scope == "prefix_and_clone":
        pool &= prefix != p
    test = (prefix == p) & (fold == k) & valid
    return pool, test


def designs(info, pool, actual, arms):
    base, state, null, raw, prefix, ends = info
    a,b = arms
    static, _ = axis_frame(raw,prefix,pool,actual,[])
    target, q = axis_frame(raw,prefix,pool,actual,PAIRS)
    missed_b, other = axis_frame(raw,prefix,pool,actual,[r for r in PAIRS if b not in r])
    all_designs=(base, np.c_[base,state], np.c_[base,ends[a]-ends[b]], np.c_[base,state,null],
                 np.c_[base,raw], np.c_[base,static], np.c_[base,target], np.c_[base,missed_b])
    return dict(zip(METHODS,all_designs)), dict(query_axes=q, arm_held_axes=other)


def fit_one(info, pool, test, fold, actual, pair):
    p, base = info[4], info[0]
    a,b=pair
    y = actual[:,a]-actual[:,b]
    available = np.isfinite(y)
    train = pool & available
    assert len(y[train]) > 16 and len(y[test]) >= 4 and base.shape[1] == 3
    loss = {m: [] for m in METHODS}
    for k in np.unique(fold[train]):
        inner = pool & (fold != k)
        validation = train & (fold == k)
        train_sub = inner & available
        features, _ = designs(info,inner,actual,pair)
        for name,x in features.items():
            result,_ = kernel_transforms(x,p,y,train_sub,validation)
            loss[name].append(np.mean(within(result-y[validation,None],p[validation])**2,axis=0))
    features, axes = designs(info,pool,actual,pair)
    forecasts = {"zero": np.zeros(test.sum())}
    diagnostics = {}
    for name,x in features.items():
        agg = np.mean(loss[name],axis=0)
        fused, df = kernel_transforms(x,p,y,train,test)
        narrow = np.argmin(agg[:len(ALPHAS)])
        wide = np.argmin(agg)
        for label,k in (("linear", narrow), ("flex", wide)):
            prefix = f"{name}_{label}"
            forecasts[prefix] = fused[:,k]
            diagnostics[prefix] = {"width": WIDTHS[k//len(ALPHAS)],
                                   "alpha": float(ALPHAS[k%len(ALPHAS)]), "df": float(df[k])}
    return forecasts, diagnostics, axes


def evaluation(scope, p, k, pair, test, obs, preds):
    a,b=pair
    result = {}
    for view,xx in obs.items():
        y = xx[test,a]-xx[test,b]
        if not np.isfinite(y).all():
            continue
        total = {}
        for name,v in preds.items():
            err = (v-y)
            total[name] = float(np.mean((err-err.mean())**2))
        result[view] = {"scope":scope, "prefix":ACTIONS[p], "fold":k, "pair":f"{ACTIONS[a]}__{ACTIONS[b]}",
                        "n": int(test.sum()), "mse":total}
    return result


def aggregate(records):
    cells = defaultdict(list)
    for record in records:
        for part,v in record.items():
            cells[v["scope"],part,v["prefix"],v["pair"]].append((v["n"],v["mse"]))
    collected = defaultdict(list)
    by_pair = {}
    for (scope,view,p,pair), rows in cells.items():
        n = sum(q for q,v in rows)
        metrics = {m: float(sum(q*v[m] for q,v in rows)/n) for m in rows[0][1]}
        by_pair[f"{scope}/{view}/{p}/{pair}"] = {m:float(np.sqrt(v)) for m,v in metrics.items()}
        collected[scope,view,"all"].append(metrics)
        collected[scope,view,p].append(metrics)
    result = {"/".join(k): {m:float(np.sqrt(np.mean([d[m] for d in metrics]))) for m in metrics[0]}
              for k,metrics in collected.items()}
    return result, by_pair


def run(args):
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"predictions").mkdir(exist_ok=True)
    reference = json.loads((args.prior/"scores.json").read_text(encoding="utf-8"))
    registered = reference["RNA_original_sources"]
    assert all(hashfile(getattr(args,k)) == v for k,v in registered.items())
    for f in ("genes.txt","groups.tsv","umi.i32"):
        assert hashfile(args.cut/f)==reference["input_hashes"][f]
    for f in ("pooled","primary"):
        path = getattr(args,f)
        assert hashfile(path)==reference["input_hashes"][f]
    tbl = inputs(args.cut,args.pooled)
    obs = observations(tbl,args.pooled,args.primary)
    rna = raw_tables(args)
    fold, old = main_folds(rna,tbl)
    clone,prefix = keys(tbl)
    prefix_id = tbl["prefixes"]
    info = np.c_[tbl["start"],tbl["cut"],np.log1p(tbl["depths"].sum(1))]
    raw = tbl["counts"].sum(1)
    raw = np.log1p(10000.*raw/raw.sum(1,keepdims=True))
    mapping = {n:i for i,n in enumerate(tbl["genes"])}
    outcomes, detail = [], []
    for p,k in product(range(3),range(5)):
        file = args.prior/"frozen"/ACTIONS[p]/f"fold_{k}.npz"
        with np.load(file,allow_pickle=False) as f:
            assert ACTIONS[p].lower() not in f["prefix_names"]
            assert not (rna[3][f["train_source"]] == k).any()
            state,null,markers,_,_ = state_for_fold(raw,prefix,mapping,f)
            ends = [state*f[f"branch_{a.lower()}_rho"]+f[f"branch_{a.lower()}_shift"] for a in ACTIONS]
        design_data = (info,state,null,markers,prefix,ends)
        for scope,pair in product(("clone","prefix_and_clone"),PAIRS):
            a,b = pair
            good = np.isfinite(obs["pooled"][:,a]-obs["pooled"][:,b])
            pool,test = holdouts(prefix_id,fold,good,p,k,scope)
            if not test.any():
                continue
            assert not set(clone[pool])&set(clone[test])
            pred, tune, axes = fit_one(design_data,pool,test,fold,obs["pooled"],pair)
            scored = evaluation(scope,p,k,pair,test,obs,pred)
            outcomes.append(scored)
            detail.append(dict(scope=scope,prefix=ACTIONS[p],fold=k,pair=pair,state_directions=axes,tuning=tune))
            filename = f"{scope}-{p}-{k}-{a}-{b}.npz"
            labels = {"actual_"+n:(y[test,a]-y[test,b]) for n,y in obs.items()}
            np.savez_compressed(args.out/"predictions"/filename,**pred,**labels,clones=clone[test],
                                known_to_old_archive=np.isin(clone[test],sorted(old)),train_fold=fold[pool & good],
                                train_prefix=prefix_id[pool & good])
    res, by_pair = aggregate(outcomes)
    result = dict(previous_frozen_score_sha256=hashfile(args.prior/"scores.json"),
                  outcome_cohort=int(len(clone)),unique_clones=len(set(clone)),scores=res,
                  by_pair=by_pair,folds=outcomes,diagnostics=detail)
    (args.out/"scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("groups","counts","genes","routes","run","cut","pooled","primary","prior","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
