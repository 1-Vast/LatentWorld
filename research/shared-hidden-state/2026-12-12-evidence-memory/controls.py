"""Fitted competition. Every weight and hyperparameter sees support units only."""
import numpy as np
from panels import digest


def unit_mse(errors, labels):
    return np.mean([errors[labels == u].mean(0) for u in np.unique(labels)], 0)


def coefficients(x, y):
    """Rows are centered in the paired support for this edge."""
    xx, xy = (x*x).mean(0), (x*y).mean(0)
    pooled = float((xy.mean()/max(xx.mean(), 1e-12)).clip(-1, 1))
    local = (xy / (xx + .05*xx.mean() + 1e-12)).clip(-2, 2)
    return pooled, local


def all_moves(x, y, q):
    """Train pairs and queries expressed as residuals."""
    pooled, local = coefficients(x, y)
    vx = np.mean(x*x, 0)
    scale = np.sqrt(vx + .05*vx.mean() + 1e-12)
    gram_x = (x / scale) / np.sqrt(x.shape[1])
    G = gram_x @ gram_x.T
    operators = {}
    for form in ('linear', 'rbf'):
        k = G
        if form == 'rbf':
            diag = np.diag(G)
            k = np.exp(G-.5*(diag[:,None]+diag[None,:]))
        for lam in (.05, .5, 5.):
            operators[form, lam] = np.linalg.inv(k + lam*np.eye(len(x)))
    cold = isinstance(q, dict)
    if cold:
        queries = np.stack(list(q.values()))
    else:
        queries = q[None]
    u = (queries / scale) / np.sqrt(x.shape[1])
    base = u @ gram_x.T
    gauss = np.exp(base - .5*((u*u).sum(-1)[...,None] + np.diag(G)))
    result = {}
    def apply(key, a, kind=None):
        j = len(result) if cold else 0
        out = queries[j]*a
        if kind:
            kq = (base if kind[0]=='linear' else gauss)[j]
            out = out + kq @ operators[kind] @ (y-x*a)
        result[key] = out
    for a in (0., .25, .5, .75, 1.):
        apply(f'const{a}', a)
    for strength in (0., .25, .6, 1.):
        a = pooled+strength*(local-pooled)
        apply(f'partial{strength}', a)
    for kind in operators:
        for ratio in (0., 1.):
            apply(f'{kind[0]}{kind[1]}_{ratio}', ratio*pooled, kind)
    if cold:
        assert tuple(result) == tuple(q)
    return result


def direct_and_path(train, source):
    path = source
    for j in range(train.shape[1]-1):
        path = all_moves(train[:,j], train[:,j+1], path)
    direct = all_moves(train[:,0], train[:,-1], source)
    return path, direct


def choose(train, blocks):
    ids = sorted(set(blocks), key=lambda v: digest('nested/'+v))
    if len(ids) < 2:
        raise ValueError('a nested control needs two independent training blocks')
    terms = []
    for group in range(min(4, len(ids))):
        val = np.isin(blocks, ids[group::4])
        ref = train[~val].mean(0)
        a, b = train[~val]-ref, train[val]-ref
        preds = direct_and_path(a, b[:,0])
        names = list(preds[0])
        errors = np.stack([((np.stack(list(d.values()), 1)-b[:,None,-1])**2).mean(2)
                           for d in preds], 1)
        terms.extend(errors[valblocks == v].mean(0) for valblocks in [blocks[val]]
                     for v in np.unique(valblocks))
    val_loss = np.mean(terms, 0)
    return [names[i] for i in val_loss.argmin(1)]


def alternatives(x, blocks, query, middle=None):
    p, d = choose(x, blocks)
    u, w = direct_and_path(x, query)
    result = dict(tuned_path=u[p], tuned_direct=w[d],
                  diagonal_path=u['partial0.25'], diagonal_direct=w['partial0.25'],
                  pooled_direct=w['partial0.0'])
    if middle is not None:
        # A two-observation direct ridge with a common 2 x 2 coefficient matrix.
        z = x[:, :2].reshape(-1, 2, x.shape[-1]).transpose(0, 2, 1).reshape(-1, 2)
        cov = z.T @ z
        theta = np.linalg.solve(cov + (.01*np.trace(cov)+1.e-9)*np.eye(2), z.T @ x[:,-1].ravel())
        result['pooled_cut'] = query*theta[0]+middle*theta[1]
    return result, [p, d]
