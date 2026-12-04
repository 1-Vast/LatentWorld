"""Project RNA state along matched culture differences; reconcile the resulting drug menu."""
from itertools import combinations

import numpy as np


def center(a):
    return a - a.mean(axis=-1, keepdims=True)


def reference(x, stages, query):
    return np.stack([x[stages == s].mean(0) for s in query])


def gram(x, q, rbf=False):
    if not rbf:
        return q @ x.T / x.shape[1]
    sq = (x*x).sum(1)
    train_dist = np.maximum(sq[:, None] + sq - 2*x@x.T, 0.)
    positive = train_dist[train_dist > 1.e-8]
    width = np.median(positive) if positive.size else 1.
    dist = np.maximum((q*q).sum(1)[:, None] + sq - 2*q@x.T, 0.)
    return np.exp(-dist/width)


def regress(x, y, q, penalty=1., rbf=False):
    k = gram(x, x, rbf)
    scale = max(float(np.trace(k))/len(k), 1.e-8)
    return gram(x, q, rbf) @ np.linalg.solve(k + penalty*scale*np.eye(len(k)), y)


def edge_data(stage, assays):
    a, b = np.triu_indices(assays.shape[1], 1)
    pairs = [(i, j) for i, j in combinations(range(len(stage)), 2) if stage[i] == stage[j]]
    if not pairs:
        return None
    i,j = np.array(pairs).T
    y = np.nanmean(assays, axis=2)
    edge = y[:, a] - y[:, b]
    target = edge[i] - edge[j]
    diff = assays[:, a] - assays[:, b]
    rep = diff[i] - diff[j]
    valid = np.isfinite(rep)
    n = valid.sum(axis=2)
    dose = np.where(valid, rep, 0.)
    sq = (dose**2).sum(axis=2)
    other = dose.sum(axis=2)**2 - sq
    ratio = np.divide(other, (n-1)*sq, out=np.ones_like(sq), where=(n>1)&(sq>1.e-14))
    w = np.clip(ratio, .1, 1.)
    pooled = np.array([1./np.count_nonzero(stage[i] == t) for t in stage[i]])
    perm = np.random.default_rng(15923).permutation(len(a))
    return a,b,i,j,target,pooled[:, None],w,w[:,perm]


def projections(train, q, i, j, stages, rbf):
    k = gram(train, train, rbf)
    kq = gram(train, q, rbf)
    denom = k[i,i] + k[j,j] - 2*k[i,j]
    local_ref = np.array([np.mean(k[stages==stages[l],l]-k[stages==stages[l],r]) for l,r in zip(i,j)])
    num = kq[:,i] - kq[:,j] - local_ref
    v = np.divide(num, denom, out=np.zeros_like(num), where=denom>1.e-8)
    return np.clip(v, -4., 4.)


def menu(edge, a, b, mean, frontier):
    n,d = mean.shape
    matrix = np.zeros((n,d,d))
    matrix[:,a,b] = edge
    matrix[:,b,a] = -edge
    weight = np.ones_like(mean)
    if frontier:
        rank = np.argsort(np.argsort(-mean, axis=1, kind="stable"), axis=1)
        weight = 1./(1. + rank/(max(1., d/8)))
    return center((matrix @ (weight/weight.sum(1,keepdims=True))[:,:,None])[:,:,0])


def comparison(x,m,rep,ids,stage,tr,te,measured_query=True,save=None):
    xs, ms, ts, tq, groups = x[tr],m[tr],stage[tr],stage[te],ids[tr]
    y = np.nanmean(rep[tr],axis=2)
    base = reference(y,ts,tq)
    relative = center(y-reference(y,ts,ts))
    cols = np.argsort(-(xs.var(0)+(ms-xs).var(0)),kind="stable")[:128]
    scale = np.maximum(np.vstack([xs,ms])[:,cols].std(0),.2)
    s, shift = xs[:,cols]/scale,(ms-xs)[:,cols]/scale
    sx = s-reference(s,ts,ts)
    z = shift-reference(shift,ts,ts)
    sq = x[te][:,cols]/scale - reference(s,ts,tq)
    predicted = regress(sx,z,sq)
    measured = (m[te]-x[te])[:,cols]/scale - reference(shift,ts,tq) if measured_query else predicted
    # Fold-local reference is held fixed for these auxiliary cross-fitted coordinates.
    cross = np.zeros_like(z)
    for name in np.unique(groups):
        train = groups!=name
        valid = (groups==name)&np.isin(ts,ts[train])
        if not valid.any():
            continue
        fit = s[train]-reference(s[train],ts[train],ts[train])
        fit_out = shift[train]-reference(shift[train],ts[train],ts[train])
        query = s[valid]-reference(s[train],ts[train],ts[valid])
        cross[valid] = regress(fit,fit_out,query)
    cross -= reference(cross,ts,ts)
    xscale = np.maximum(xs.std(0),.2)
    dx = (xs-reference(xs,ts,ts))/xscale
    dq = (x[te]-reference(xs,ts,tq))/xscale
    out = {}
    for p in (.1,1.,10.):
        for k in ('linear','rbf'):
            out[f'direct_{k}_{p}'] = regress(dx,relative,dq,p,k=='rbf')
    out['R09'] = regress(z,relative,predicted)
    data = edge_data(ts,rep[tr])
    if save is not None:
        np.savez_compressed(save,train=tr,test=te,genes=cols,scale=scale,stage_train=ts,
                            stage_test=tq,origin=sx,delta=z,delta_cross=cross,delta_query=predicted,
                            menu_common=base,utility=relative,
                            pair_weights=data[6] if data is not None else [],
                            pair_index=np.stack(data[2:4]) if data is not None else [])
    for key,query in [('open',predicted),('restart',measured)]:
        mem = {}
        for r in range(10,16):
            if data is None:
                v = np.zeros_like(base)
            else:
                a,b,i,j,dy,pool,reliable,shuffled = data
                nonlinear = r >= 13
                if nonlinear not in mem:
                    mem[nonlinear] = projections(z,query,i,j,ts,nonlinear)
                proj = mem[nonlinear]
                if r == 15:
                    proj = .5*(proj+projections(cross,query,i,j,ts,True))
                w = pool * (1. if r==10 else shuffled if r==12 else reliable)
                e = proj @ (w*dy) / w.sum(axis=0)
                v = menu(e,a,b,base,r>=14)
            out[f'R{r}' if key=='open' else f'restart{r}'] = v
    return base,out
