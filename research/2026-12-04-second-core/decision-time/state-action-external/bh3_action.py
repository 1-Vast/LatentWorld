"""Fold-wise gliomasphere test on the authors' unrounded Figure 2 data."""
from pathlib import Path
from itertools import product
import argparse
import hashlib
import json
import numpy as np
import openpyxl


def observations(file):
    book = openpyxl.load_workbook(file, read_only=True, data_only=True)
    sheet = list(book['Fig. 2'].values)
    omics = {}
    outcomes = {}
    for col in range(21, 29):
        name = sheet[1][col]
        omics[name, 0] = np.array([[float(sheet[i][col]) for i in (2, 3, 4)]])
    for i in range(8, 16):
        row = sheet[i]
        wt = row[21] is not None
        j = 21 if wt else 23
        outcomes[row[20], 0] = (int(wt), row[j + 1] - row[j])
    for k, (start, first) in enumerate([(61, 11), (67, 15)], 1):
        for j in (1, 3, 5, 7):
            name = sheet[start][j]
            omics[name, k] = np.array([[float(sheet[i][jj]) for i in range(start+1, start+4)]
                                       for jj in (j, j + 1)])
        for row in sheet[61:69]:
            j = first if row[first] is not None else first + 2
            outcomes[row[10], k] = (int(j == first), float(row[j + 1])-float(row[j]))
    keys = sorted(omics)
    omat = np.array([omics[key].mean(axis=0) for key in keys])
    geno = np.array([outcomes[key][0] for key in keys], float)
    y = np.array([outcomes[key][1] for key in keys], float)
    ids = np.array([key[0] for key in keys])
    prime = np.array([key[1] for key in keys])
    return ids, prime, geno, omat, y, omics


def design(prime, geno, state, mode):
    shared = np.eye(3)[prime][:, 1:]
    if mode == 'common':
        return shared
    geno = geno[:, None]
    base = np.column_stack([shared, geno, shared * geno])
    if mode == 'start':
        return base
    if mode == 'selective':
        axis = state[:, :1] - state[:, 1:].mean(axis=1, keepdims=True)
        return np.column_stack([base, axis])
    return np.column_stack([base, state])


def fitted(x, y, groups, use, mode, alpha):
    w = np.array([1 / sum(groups[use] == g) for g in groups[use]])
    w /= w.sum()
    xmean = w @ x[use]
    z = x[use] - xmean
    scale = np.sqrt(w @ (z ** 2))
    scale[scale < 1e-12] = 1.
    z /= scale
    m = w @ y[use]
    if mode == 'kernel':
        sq = ((z[:, None] - z[None])**2).sum(axis=-1)
        bw = np.median(sq[sq>1e-12]) if np.any(sq>1e-12) else 1.
        gram = np.exp(-sq / bw)
        coef = np.linalg.solve(gram + np.diag(alpha / w), y[use] - m)
        return lambda t: m + np.exp(-((((t-xmean)/scale)[:,None] - z[None])**2).sum(-1)/bw) @ coef
    coef = np.linalg.solve((z.T * w) @ z + alpha * np.eye(z.shape[1]), (z.T * w) @ (y[use]-m))
    return lambda t: m + ((t-xmean)/scale) @ coef


def source_mse(y, p, ids):
    return np.array([np.mean((y[ids==g] - p[ids==g])**2) for g in sorted(set(ids))])


def selected(x, y, ids, train, mode):
    grid = (.001, .03, .3, 3.)
    scores = []
    for a in grid:
        err = []
        for g in np.unique(ids[train]):
            val = train & (ids == g)
            fit = fitted(x,y,ids,train & (ids != g),mode,a)
            err.append(np.mean((fit(x[val])-y[val])**2))
        scores.append(np.mean(err))
    a = grid[int(np.argmin(scores))]
    return fitted(x, y, ids, train, mode, a), a


def main(root):
    source = root / 'raw' / 'source.xlsx'
    ids, prime, geno, state, y, reps = observations(source)
    names = ['common','start','selective','full','kernel','skip','swap']
    preds = dict((n,np.zeros_like(y)) for n in names)
    alphas = {}
    fold_swap = []
    rep_predictions = []
    for g in np.unique(ids):
        train = ids != g
        test = ~train
        alphas[g] = {}
        for mode in names[:5]:
            x = design(prime, geno, state, mode)
            fit, alpha = selected(x,y,ids,train,mode)
            preds[mode][test] = fit(x[test])
            alphas[g][mode] = alpha
            if mode != 'selective':
                continue
            skip = state.copy()
            individual_swaps = []
            for i in np.where(test)[0]:
                pool = np.where(train & (prime==prime[i]) & (geno==geno[i]))[0]
                assert len(pool) > 0
                skip[i] = state[pool].mean(0)
                alt = design(np.repeat(prime[i],len(pool)), np.repeat(geno[i],len(pool)),state[pool],mode)
                individual_swaps.extend((i,j,float(v)) for j,v in zip(pool,fit(alt)))
                preds['swap'][i] = fit(alt).mean()
                rep = reps[ids[i], prime[i]]
                rep_predictions.append((int(i),list(map(float,fit(design(np.repeat(prime[i],len(rep)),np.repeat(geno[i],len(rep)),rep,mode))))))
            preds['skip'][test] = fit(design(prime, geno, skip, mode)[test])
            fold_swap.extend(individual_swaps)
    by_source = {n:source_mse(y,p,ids) for n,p in preds.items()}
    sq = np.zeros_like(y)
    for i in range(len(y)):
        sq[i] = np.mean([(p-y[i])**2 for j,k,p in fold_swap if i==j])
    random_swap_mse = np.array([sq[ids==g].mean() for g in sorted(set(ids))])
    rmse = {n:float(np.sqrt(m.mean())) for n,m in by_source.items()}
    rmse['swap_draw'] = float(np.sqrt(random_swap_mse.mean()))
    signs = {n:int((preds[n]*y>0).sum()) for n in names}
    changes = {}
    for n,p in preds.items():
        diffs = np.array([y[ids==g] - y[ids==g][0] for g in np.unique(ids) if sum(ids==g)==3])[:,1:]
        phat = np.array([p[ids==g] - p[ids==g][0] for g in np.unique(ids) if sum(ids==g)==3])[:,1:]
        changes[n] = dict(rmse=float(np.sqrt(np.mean((diffs-phat)**2))),sign=int((diffs*phat>0).sum()),n=int(diffs.size))
    changes['no_change'] = dict(rmse=float(np.sqrt(np.mean(diffs**2))),sign=0,n=int(diffs.size))
    results = dict(n_backgrounds=len(set(ids)),n_rows=len(y),positive_effect=int(sum(y>0)),backgrounds_crossed=sum((len(set(y[ids==g]>0))>1) for g in np.unique(ids)),rmse=rmse,signs=signs,prime_contrasts=changes,source_names=list(np.unique(ids)),by_source_rmse={n:list(np.sqrt(m)) for n,m in by_source.items()},correct_vs_random_swap_wins=int((by_source['selective']<random_swap_mse-1e-12).sum()),sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (root/'scores.json').write_text(json.dumps(results,indent=2))
    (root/'fit.json').write_text(json.dumps(alphas,indent=2))
    (root/'replicate_predictions.json').write_text(json.dumps(rep_predictions))
    np.savez(root/'full.npz',ids=ids,prime=prime,geno=geno,state=state,target=y,swap_records=fold_swap,**preds)
    print(json.dumps({k:results[k] for k in ('n_backgrounds','n_rows','positive_effect','rmse','prime_contrasts','correct_vs_random_swap_wins')},indent=1))


if __name__ == '__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);main(a.parse_args().root)

