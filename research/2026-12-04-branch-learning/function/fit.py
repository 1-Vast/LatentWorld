"""Test a frozen, rank-matched predictive midpoint on two measured drug menus."""
import argparse
import hashlib
import json
import os
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np


ARCHIVE = Path('/root/autodl-tmp')
OUTPUT = Path.cwd()


def panels(rebuild=False):
    chla = ARCHIVE / 'lcw_stage2_direction100_20261204'
    if rebuild:
        sys.path.insert(0, str(chla))
        from panels import chla as read_chla
        os.chdir(chla)
        try:
            cells = read_chla()
        finally:
            os.chdir(OUTPUT)
    else:
        with (chla / 'raw/chla.pkl').open('rb') as f:
            cells = pickle.load(f)
    idx = np.flatnonzero(cells.paired)
    reps = cells.reps['low'][idx]
    yield 'CHLA9', cells.ids[idx], cells.stage[idx], cells.start[idx], cells.mid[idx], reps, cells.acts['low']

    a673 = ARCHIVE / 'lcw_stage2_amplitude50_20261204'
    sys.path.insert(0, str(a673))
    from data import ewing
    os.chdir(a673)
    try:
        panel, _ = ewing()
    finally:
        os.chdir(OUTPUT)
    yield 'A673', panel.ids, panel.context, panel.start, panel.middle, panel.all_doses[:, 3], panel.acts


def stage_means(x, stage, tr, target):
    result = []
    for label in stage[target]:
        rows = tr[stage[tr] == label]
        result.append(x[rows].mean(0) if len(rows) else x[tr].mean(0))
    return np.asarray(result)


def centered(x):
    return x - x.mean(-1, keepdims=True)


def ridge(train_x, train_y, query_x):
    gram = train_x @ train_x.T
    reg = max(float(np.trace(gram) / len(gram)), 1.e-8)
    return (query_x @ train_x.T) @ np.linalg.solve(gram + reg * np.eye(len(gram)), train_y)


def fit_fold(ids, stage, x, mid, y, tr, te):
    # All data-dependent parameters of the forward path use the training lineages.
    panel_score = mid[tr].var(0) + (mid[tr] - x[tr]).var(0)
    cols = np.argsort(-panel_score, kind='stable')[:128]
    scale = np.maximum(np.vstack([mid[tr][:, cols], x[tr][:, cols]]).std(0), .2)
    dx = (mid[:, cols] - x[:, cols]) / scale
    start = x[:, cols] / scale
    all_idx = np.arange(len(x))
    obs = dx - stage_means(dx, stage, tr, all_idx)
    origin = start - stage_means(start, stage, tr, all_idx)
    common = stage_means(y, stage, tr, all_idx)
    utility = centered(y - common)
    pred = ridge(origin[tr], obs[tr], origin[te])
    direct = common[te] + ridge(origin[tr], utility[tr], origin[te])
    # Stage-specific direct baselines have access to the exact same protocol.
    scale_full = np.maximum(x[tr].std(0), .2)
    xfull = (x - stage_means(x, stage, tr, all_idx)) / scale_full
    direct_full = common[te] + ridge(xfull[tr], utility[tr], xfull[te])

    cross_d, cross_y = np.zeros_like(obs[tr]), np.zeros_like(utility[tr])
    for g in np.unique(ids[tr]):
        positions = np.flatnonzero(ids[tr] == g)
        val, fit = tr[positions], tr[ids[tr] != g]
        valid = np.isin(stage[val], stage[fit])
        if not valid.any():
            continue
        positions, val = positions[valid], val[valid]
        sx = start[fit] - stage_means(start, stage, fit, fit)
        dq = dx[fit] - stage_means(dx, stage, fit, fit)
        sq = start[val] - stage_means(start, stage, fit, val)
        uq = centered(y[fit] - stage_means(y, stage, fit, fit))
        cross_d[positions] = ridge(sx, dq, sq)
        cross_y[positions] = centered(y[val] - stage_means(y, stage, fit, val)) - ridge(sx, uq, sq)
    # Isolate protocol-matched covariance in out-of-lineage predictions.
    seq = np.arange(len(tr))
    cross_d -= stage_means(cross_d, stage[tr], seq, seq)
    cross_y -= stage_means(cross_y, stage[tr], seq, seq)
    association = cross_y.T @ cross_d
    base_rows = obs[tr] / max(np.linalg.norm(obs[tr]), 1.e-10)
    supervised = association / max(np.linalg.norm(association), 1.e-10)
    rng = np.random.default_rng(12909)
    _, _, pca = np.linalg.svd(base_rows, full_matrices=False)
    _, _, joint = np.linalg.svd(np.vstack([base_rows, supervised]), full_matrices=False)
    rand, _ = np.linalg.qr(rng.normal(size=(len(cols), 2)))
    projectors = {'state':pca[:2].T, 'branch':joint[:2].T, 'random':rand}

    # Adjacent rows form one pair at the same protocol in the same held-out fold.
    partner = np.arange(len(te)).reshape(-1, 2)[:, ::-1].ravel()
    results = {'common':common[te], 'direct':direct, 'direct_full':direct_full, 'skip':direct}
    for name, p in projectors.items():
        train_z = obs[tr] @ p
        for label, d in [('open', pred), ('swap', pred[partner]), ('restart', obs[te]), ('restart_swap', obs[te][partner])]:
            results[name + '_' + label] = direct + ridge(train_z, cross_y, d @ p)
    return results, dict(cols=cols, scale=scale, train=tr, test=te,
                         basis_state=projectors['state'], basis_branch=projectors['branch'],
                         crossfit_target=cross_y, crossfit_shift=cross_d, train_displacements=obs[tr],
                         train_rna=origin[tr], train_utility=utility[tr], query_direct=direct)


def fit_panel(tag, ids, stage, x, mid, rep, actions, out, audit):
    ids, stage = np.array(ids).astype(str), np.array(stage).astype(str)
    y = np.nanmean(rep, axis=-1)
    assert np.isfinite(x).all() and np.isfinite(mid).all() and np.isfinite(y).all()
    prediction, row_i, row_j, folds = {}, [], [], []
    max_origin_leak = 0.
    nfold = 0
    for fold, hold in enumerate(combinations(np.unique(ids), 2)):
        tr = np.flatnonzero(~np.isin(ids, hold))
        pairs = []
        for t in np.unique(stage[tr]):
            a = np.flatnonzero((ids == hold[0]) & (stage == t))
            b = np.flatnonzero((ids == hold[1]) & (stage == t))
            if len(a) and len(b):
                assert len(a) == len(b) == 1
                pairs.extend([int(a[0]), int(b[0])])
        if not pairs:
            continue
        nfold += 1
        te = np.asarray(pairs)
        assert not set(ids[te]).intersection(ids[tr])
        model, coeff = fit_fold(ids, stage, x, mid, y, tr, te)
        if audit:
            rng = np.random.default_rng(204 + fold)
            m, u = mid.copy(), y.copy()
            held = ~np.isin(ids, ids[tr])
            m[held] = rng.normal(25, 7, size=m[held].shape)
            u[held] = rng.normal(-14, 9, size=u[held].shape)
            check, _ = fit_fold(ids, stage, x, m, u, tr, te)
            for k in model:
                if 'restart' not in k:
                    max_origin_leak = max(max_origin_leak, float(np.max(np.abs(model[k] - check[k]))))
        for k, v in model.items():
            prediction.setdefault(k, []).append(v)
        np.savez_compressed(out / f'{tag}-weights-{fold}.npz', **coeff)
        row_i.extend(te)
        row_j.extend(te.reshape(-1, 2)[:, ::-1].ravel())
        folds.extend([fold] * len(te))
    outputs = {k:np.vstack(v) for k, v in prediction.items()}
    i, j = np.array(row_i), np.array(row_j)
    np.savez_compressed(out / f'{tag}.npz', **outputs, truth=y[i], rep=rep[i],
                        ids=ids[i], stage=stage[i], row=i, partner=j, fold=folds, actions=np.array(actions))
    return dict(lineages=len(set(ids[i])), actual_menus=len(set(i)), folds=nfold,
                pairs=len(i)//2, fold_menus=len(i), drugs=len(actions),
                test_label_midpoint_poison=max_origin_leak if audit else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('predictions'))
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--audit', action='store_true')
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True)
    data = {}
    for panel in panels(opt.rebuild):
        data[panel[0]] = fit_panel(*panel, opt.out, opt.audit)
    data['frozen_protocol'] = hashlib.sha256(Path('PROTOCOL.md').read_bytes()).hexdigest()
    (opt.out / 'receipt.json').write_text(json.dumps(data, indent=2))
    print(json.dumps(data))


if __name__ == '__main__':
    main()

