"""Evaluate a measured-state conditional distribution over complete actions on Busch screens."""
import argparse
import json
import os
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pyreadr
from scipy.spatial.distance import cdist
import data as source


BASE = Path('/root/autodl-tmp')
DATA = BASE / 'lcw_midpoint_diagnosis100_20261203'
DRUGS = 20
THRESHOLD = 10.
PAIRS = np.triu_indices(DRUGS, 1)
DIRECT = list(product(('linear', 'rbf'), (.03, .3, 3., 30.)))
MIX = list(product(('rna', 'future'), (0., .5, 2., 8.)))


def load_data():
    cwd = Path.cwd()
    os.chdir(DATA)
    try:
        d = source.busch()
    finally:
        os.chdir(cwd)
    first = pyreadr.read_r(str(BASE / 'lcw_switch50_20261203.eNV2CA/panscreen.rds'))[None]
    ok = (abs(first.Dose.astype(float)-.1) <= 1e-6) & (first.Treatment == 'Vemurafenib')
    first = first[ok & first.Name.isin(d.acts) & first.CellLine.isin(d.ids)]
    tab = first.pivot(index='CellLine', columns='Name', values='Toxicity').loc[:, d.acts].dropna()
    ids = np.array(d.ids)[d.protocol == 'Vemurafenib']
    tissue = d.protocol == 'Vemurafenib'
    primary = np.full((len(ids), DRUGS, 1), np.nan)
    matched = np.flatnonzero(np.isin(ids, tab.index))
    primary[matched, :, 0] = tab.loc[ids[matched]].to_numpy(float)
    assert len(matched) == 4 and len(ids) == 9
    return ids, d.acts, d.delta[tissue], d.s[tissue], primary, d.repy[tissue], matched


def center(x):
    return x - x.mean(axis=-1, keepdims=True)


def coordinates(x, train, y):
    v = x - x[train].mean(0)
    v /= np.maximum(.15, x[train].std(0))
    # Retain all training-observed genes, without selecting using target labels.
    k = (v @ v.T) / x.shape[1]
    k /= max(k[train, train].mean(), 1e-9)
    dist = np.maximum(k.diagonal()[:, None]+k.diagonal()[None, :]-2*k, 0.)
    scale = max(np.median(dist[np.ix_(train, train)][np.triu_indices(len(train), 1)])
                if len(train) > 1 else 1., 1e-9)
    rbf = np.exp(-dist/scale)
    m = y[train].mean(0)
    smooth = k[:, train] @ np.linalg.solve(k[np.ix_(train, train)] + np.eye(len(train)), y[train]-m)
    task_dist = cdist(center(smooth), center(smooth), 'sqeuclidean')
    dscale = max(np.mean(task_dist[np.ix_(train, train)]), 1e-9)
    return dict(linear=k, rbf=rbf, rna=dist/scale, future=task_dist/dscale)


def ridge(k, ids, y, spec):
    kernel = k[spec[0]]
    m = y[ids].mean(0)
    beta = np.linalg.solve(kernel[np.ix_(ids, ids)] + spec[1]*np.eye(len(ids)), y[ids]-m)
    return m + kernel[:, ids] @ beta


def weights(k, tr, i, option):
    logit = -option[1] * k[option[0]][i, tr]
    w = np.exp(logit-logit.max())
    return w/w.sum()


def es(u, w, y):
    u, y = center(u), center(y)
    a = np.linalg.norm(u-y, axis=1) @ w
    return (a - .5*w@cdist(u, u)@w)/np.sqrt(DRUGS)


def choose(x, y, tr):
    mse, energy = np.zeros(len(DIRECT)), np.zeros(len(MIX))
    for i in tr:
        sub = tr[tr != i]
        k = coordinates(x, sub, y)
        for j, opt in enumerate(DIRECT):
            mse[j] += (center(ridge(k, sub, y, opt)[i]-y[i])**2).mean()
        for j, opt in enumerate(MIX):
            energy[j] += es(y[sub], weights(k, sub, i, opt), y[i])
    return DIRECT[np.argmin(mse)], MIX[np.argmin(energy)]


def scrambled(u, w, seed=729):
    # Randomly rotate each drug's rank coordinate. Integrating the resulting
    # piecewise-constant vector exactly preserves every weighted marginal.
    rng = np.random.default_rng(seed)
    shift = rng.random(DRUGS)
    cum = w.cumsum()
    knots = np.unique(np.r_[0., 1., (cum[:, None]-shift[None, :]).ravel()%1])
    mass = np.diff(knots)
    pos = ((knots[1:]+knots[:-1])[:, None]/2+shift[None, :])%1
    index = np.searchsorted(cum, pos).clip(0, len(w)-1)
    vals = u[index, np.arange(DRUGS)]
    return vals, mass


def make(u, p):
    a, b = PAIRS
    margin = u[:, a]-u[:, b]
    regret = u.max(1)[:, None]-u
    return dict(mean=p@u, pair=p@((margin>0)+.5*(margin==0)), severe=p@(regret>THRESHOLD),
                energy_self=float(p@cdist(center(u), center(u))@p), scenarios=u, weight=p)


def effects(x, yrep, tr, i, j, specs):
    y = yrep.mean(-1)
    k = coordinates(x, tr, y)
    direct, mix = specs
    m = ridge(k, tr, y, direct)
    u = y[tr]
    p0 = np.ones(len(u))/len(u)
    out = {'common': (u, p0), 'point': (m[[i]], np.ones(1)),
           'ridge_uniform': (u-u.mean(0)+m[i], p0)}
    for who, idx in (('self', i), ('swap', j)):
        w = weights(k, tr, idx, mix)
        centered = u - w@u + m[idx]
        out['mixture_'+who] = u, w
        out['anchored_'+who] = centered, w
        if who == 'self':
            out['scrambled'] = scrambled(centered, w)
            # Integrate a symmetric empirical technical readout error per
            # action, without assuming replicate headers align cultures.
            if yrep.shape[-1] == 2:
                noise = (yrep[tr, :, 0]-yrep[tr, :, 1])*.5
                rng = np.random.default_rng(155)
                one = noise*rng.choice([-1,1], size=noise.shape)
                out['rep_noise'] = np.vstack((centered+one, centered-one)), np.tile(w/2, 2)
    return {n:make(*d) for n,d in out.items()}


def evaluate(pred, truth):
    u, w, mu, probs, sev = (pred[n] for n in ('scenarios','weight','mean','pair','severe'))
    mean_choice = int(np.argmax(mu))
    # Equal risk estimates use larger mean utility.
    tail_choice = int(np.lexsort((-mu, np.round(sev, 12)))[0])
    diff = truth[PAIRS[0]]-truth[PAIRS[1]]
    pair = (diff>0)+.5*(diff==0)
    regret = truth.max()-truth
    return dict(energy=float(es(u,w,truth)), pair_brier=float(((probs-pair)**2).mean()),
                severe_brier=float(((sev-(regret>THRESHOLD))**2).mean()),
                centered_rmse=float(np.sqrt(np.mean(center(mu-truth)**2))),
                regret_mean=float(regret[mean_choice]),regret_tail=float(regret[tail_choice]),
                bad_mean=float(regret[mean_choice]>THRESHOLD),bad_tail=float(regret[tail_choice]>THRESHOLD),
                pick_mean=mean_choice,pick_tail=tail_choice)


def run(out):
    ids, drugs, x, starts, primary, follow, both = load_data()
    out.mkdir(parents=True, exist_ok=True)
    jsondata = dict(ids=ids.tolist(), actions=list(drugs), matched=ids[both].tolist(),
                    origin_between_clone_difference=float(np.ptp(starts, axis=0).max()), screens={})
    for label, available, src, target in [('follow_to_first',np.arange(len(ids)),follow,primary),
                                         ('first_to_follow',both,primary,follow),
                                         ('matched_follow_to_first',both,follow,primary)]:
        records, decisions, cases, weights_dir = [], [], [], out/label
        weights_dir.mkdir(exist_ok=True)
        for l,r in combinations(both,2):
            tr = available[(available!=l)&(available!=r)]
            assert set(tr).isdisjoint([l,r])
            specs = choose(x,src.mean(-1),tr)
            snapshots = {}
            for i,j in [(l,r),(r,l)]:
                forecasts = effects(x,src,tr,i,j,specs)
                snapshots[i] = forecasts
                yy = target[i].mean(-1)
                for name, pred in forecasts.items():
                    metrics = evaluate(pred,yy)
                    records.append(dict(model=name, origin=str(ids[i]), **metrics))
                    np.savez_compressed(weights_dir/f'{i}-{j}-{name}.npz', **pred,
                                        target=yy,train=tr,xrow=i,swaprow=j)
                a = forecasts['anchored_self']; b = forecasts['scrambled']
                decisions.append(dict(source=str(ids[i]), swap=str(ids[j]), params=specs,
                                      marginal_mean_error=float(np.max(abs(a['mean']-b['mean'])))))
            t = np.concatenate((primary[[l,r]],follow[[l,r]]),axis=2)
            signs=np.sign(t[:, PAIRS[0]]-t[:, PAIRS[1]])
            stable=(signs[0,:,0]*signs[1,:,0]<0)&(signs==signs[:,:,[0]]).all(axis=(0,2))
            for p in np.flatnonzero(stable):
                a,b=PAIRS[0][p],PAIRS[1][p]
                cases.append({n:bool(all(np.sign(snapshots[i][n]['mean'][a]-snapshots[i][n]['mean'][b])==
                                             signs[h,p,0] for h,i in enumerate((l,r)))) for n in snapshots[l]})
        by={}
        for name in sorted(set(d['model'] for d in records)):
            rr=[d for d in records if d['model']==name]
            metrics=[k for k in rr[0] if k not in ('model','origin','pick_tail','pick_mean')]
            by[name]={a:{k:float(np.mean([r[k] for r in rr if r['origin']==a])) for k in metrics}
                      for a in ids[both]}
        result={n:{metric:float(np.mean([d[metric] for d in orig.values()])) for metric in next(iter(orig.values()))} for n,orig in by.items()}
        strict={n:sum(row[n] for row in cases) for n in cases[0]}
        (weights_dir/'decisions.json').write_text(json.dumps(dict(params=decisions,full=records),indent=2))
        assert len(cases)==35
        jsondata['screens'][label]=dict(train_counts=len(available)-2,test_clones=len(both),overlapping_folds=6,
                                       scores=result,by_origin=by,strict_pairs=strict,number_pairs=len(cases),
                                       max_marginal_mean_change=max(d['marginal_mean_error'] for d in decisions),
                                       selected_params=[d['params'] for d in decisions[::2]])
    (out/'summary.json').write_text(json.dumps(jsondata,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    run(p.parse_args().out)
