"""A conditional action potential fitted on measured within-prefix contrasts."""
import numpy as np
from scipy.linalg import solve

FAMILIES = ("common", "mid", "change", "mono", "origin_mid", "bounded", "mono_state", "supported", "direct_state", "shrink")
RATES = (.5, .25, .75, .35, .6, .15, .9, .45, .2, .7)
PENALTIES = (1., .15, 3., .5, .05, 2., .25, 5., .08, .8)
SPECS = [(family, RATES[(k+t)%10], PENALTIES[(2*k+t)%10]) for k in range(10) for t, family in enumerate(FAMILIES)]


def design(kind, a, s, z, center, scale, mono):
    d = z-s
    if kind == "common":
        return a
    if kind in ("mono", "mono_state"):
        if mono is None:
            i, j = np.triu_indices(a.shape[1], 1)
            action = np.column_stack((a, a[:, i]*a[:, j]))
        else:
            action = a @ mono
        if kind == "mono":
            return action
    else:
        action = a
    q = np.column_stack((s, z, d))
    q = (q-center)/scale
    width = z.shape[1]
    if kind == "direct_state":
        q = q[:, :width]
    elif kind == "origin_mid":
        q = q[:, :2*width]
    elif kind in ("change", "supported"):
        q = q[:, 2*width:]
    else:
        q = q[:, width:2*width]
    if kind in ("bounded", "mono_state"):
        q = np.tanh(q)
    if kind == "supported":
        q = q / np.maximum(1., np.linalg.norm(q, axis=1, keepdims=True) / np.sqrt(width))
    return (q[:, :, None]*action[:, None, :]).reshape(len(a), -1)


class Potential:
    def __init__(self, fold):
        a = fold.a
        # Both legacy common predictors are affine in their action features.
        self.base = np.linalg.lstsq(np.c_[np.ones(len(a)), a], fold.b, rcond=None)[0]
        assert np.max(abs(self.base[0]+a@self.base[1:]-fold.b)) < 1e-7
        triples = np.column_stack((fold.s, fold.z, fold.z-fold.s))[fold.tr]
        self.center = triples.mean(0)
        self.scale = np.maximum(triples.std(0), .25)
        self.mono = fold.mono
        self.blocks = []
        self.factor = 1.

    def predict(self, a, s, z, shared=False):
        value = self.base[0]+a@self.base[1:]
        for kind, coef in self.blocks:
            if not shared or kind in ("common", "mono"):
                value = value + design(kind, a, s, z, self.center, self.scale, self.mono)@coef
        return self.factor*value

    def propose(self, f, spec, current):
        kind, rate, reg = spec
        if kind == "shrink":
            factor = 1.-.35*rate
            return (kind, factor), factor*current
        x = design(kind, f.a, f.s[f.g], f.z[f.g], self.center, self.scale, self.mono)
        diff = x[f.i]-x[f.j]
        residual = f.dy-(current[f.i]-current[f.j])
        weights = np.sqrt(f.w/f.w.sum())[:, None]
        v, y = diff*weights, residual*weights
        # Solve on the smaller side for wide state-by-action blocks.
        dual = v.shape[0] < v.shape[1]
        gram = v@v.T if dual else v.T@v
        penalty = max(float(np.sum(v*v)/max(1, min(v.shape))), 1e-7)*reg
        gram.flat[::len(gram)+1] += penalty
        coef = v.T@solve(gram, y, assume_a="pos") if dual else solve(gram, v.T@y, assume_a="pos")
        coef *= rate/self.factor
        return (kind, coef), current+self.factor*x@coef

    def accept(self, proposal):
        kind, value = proposal
        if kind == "shrink":
            self.factor *= value
        else:
            self.blocks.append(proposal)
