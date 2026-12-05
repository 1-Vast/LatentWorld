"""Cross-fitted residual readouts sharing a deployment-visible origin baseline."""
import itertools
from functools import partial
import numpy as np

from adapter import KernelFit, corr, valid


def grid():
    return list(itertools.product(('linear', 'quadratic'),
                                  ('linear', 'saturated', 'signed_square', 'absolute', 'radial'),
                                  (.20, .65, 2., 6., 20.)))


def features(z, mode):
    if mode == 'linear':
        return z
    if mode == 'saturated':
        return np.tanh(z)
    if mode == 'signed_square':
        return z * np.abs(z)
    multiplier = np.abs(z) if mode == 'absolute' else np.sqrt(np.mean(z*z, axis=1, keepdims=True))
    return np.column_stack((z, z*multiplier))


def scale(rows):
    sd = rows.std(0)
    floor = max(1e-8, .1 * np.median(sd[sd > 0]) if (sd > 0).any() else 1.)
    return np.maximum(sd, floor)


def constant(mean, q):
    return np.broadcast_to(mean, (len(q), len(mean)))


def strong(x, y):
    if len(x) < 3:
        return partial(constant, y.mean(0))
    choices = [('mean', 0)] + list(itertools.product(('linear', 'rbf'), (.25, 2., 16., 128.)))
    ranks = []
    for kind, regularizer in choices:
        residuals = []
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            pred = y[keep].mean(0) if kind == 'mean' else KernelFit(x[keep], y[keep], regularizer, kind)(x[[i]])[0]
            residuals.append(np.sqrt(np.mean((y[i] - pred)**2)))
        ranks.append(np.mean(residuals))
    kind, regularizer = choices[int(np.argmin(ranks))]
    if kind == 'mean':
        return partial(constant, y.mean(0))
    return KernelFit(x, y, regularizer, kind)


class PartialReadout:
    def __init__(self, x, m, y, repeats, train):
        self.x, self.m = x, m
        self.xy = xy = train[valid(x[train]) & valid(y[train])]
        self.xm = xm = train[valid(x[train]) & valid(m[train])]
        if min(len(xm), len(xy)) < 2:
            raise ValueError('need two measured sources in each training relation')
        self.y = y
        observed = train[valid(y[train])]
        self.common = y[observed].mean(0)
        self.fit_base = strong(x[xy], y[xy])
        self.ymean = y[xy].mean(0)
        self.outcome_residual = np.stack([
            y[i] - y[observed[observed != i]].mean(0)
            - strong(x[xy[xy != i]], y[xy[xy != i]])(x[[i]])[0] + y[xy[xy != i]].mean(0) for i in xy
        ])
        self.mu = m[xm].mean(0)
        self.scale_m = scale(m[xm]); self.center_x = x[xy].mean(0); self.scale_x = scale(x[xy])
        n = train[valid(repeats[train,0]) & valid(repeats[train,1])]
        self.rep = (np.sqrt(.25 + .75*np.clip(corr(repeats[n,0], repeats[n,1]), 0, 1))
                    if len(n) >= 3 else np.ones(m.shape[1]))
        self.first = {}
        self.train_features = {}
        self.measured = np.flatnonzero(valid(m[xy]))
        for kind in ('linear', 'quadratic'):
            model = KernelFit(x[xm], m[xm], 1., kind)
            self.first[kind] = model
            oof_rows = []
            for src in xy:
                ids = xm[xm != src]
                oof_rows.append(KernelFit(x[ids], m[ids], 1., kind)(x[[src]])[0])
            self.train_features[kind] = np.stack(oof_rows)
        self.zero = np.zeros((1, m.shape[1])); self.zero_x = np.zeros((1, x.shape[1]))

    def base(self, x):
        return self.common + self.fit_base(x) - self.ymean

    def middle(self, value, linear):
        return ((value - self.mu) - .5*(linear - self.mu)) / self.scale_m * self.rep

    def candidate(self, q, spec):
        kind, mode, reg = spec
        measured = self.measured
        lin = self.train_features['linear']
        ztrain = self.middle(self.train_features[kind], lin)
        mtrain = self.middle(self.m[self.xy[measured]], lin[measured])
        head = KernelFit(features(np.vstack([ztrain, mtrain]), mode),
                         np.vstack([self.outcome_residual, self.outcome_residual[measured]]), reg, 'linear')
        xq = self.x[q]; lin_q = self.first['linear'](xq)
        zq = self.middle(self.first[kind](xq), lin_q)
        actual = self.middle(self.m[q], lin_q)
        anchor = head(features(self.zero, mode))
        open_update = head(features(zq, mode)) - anchor
        restart_update = head(features(actual, mode)) - anchor
        xtrain = (self.x[self.xy] - self.center_x) / self.scale_x
        xtest = (xq - self.center_x) / self.scale_x
        direct = KernelFit(features(xtrain, mode), self.outcome_residual, reg, kind)
        direct_update = direct(features(xtest, mode)) - direct(features(self.zero_x, mode))
        self.heads = (head, direct)
        return open_update, direct_update, restart_update
