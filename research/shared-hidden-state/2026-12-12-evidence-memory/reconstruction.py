"""Paired support reconstruction for a population, with a common local and history reference."""
import numpy as np


class Reference:
    def __init__(self, x, y, kernel, strength):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.ndim != 2 or x.shape != y.shape or len(x)<2 or not x.shape[1]:
            raise ValueError('paired training populations with a shared width are required')
        if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(strength) and strength>0):
            raise ValueError('need finite values and positive regularization or temperature')
        if kernel not in ('linear','rbf','attention'):
            raise ValueError('unknown reconstruction')
        self.x, self.y = x-x.mean(0), y-y.mean(0)
        var = np.mean(self.x**2,0)
        self.scale = np.sqrt((var+.05*var.mean()+1e-12)*len(var))
        self.keys = self.x/self.scale
        self.kernel = kernel
        self.strength = strength
        if kernel != 'attention':
            self.inverse = np.linalg.solve(self.similarity(self.x)+strength*np.eye(len(x)), np.eye(len(x)))

    def similarity(self, u):
        s = u/self.scale
        dot = s@self.keys.T
        if self.kernel=='linear':
            return dot
        logk = dot - .5*((s*s).sum(-1,keepdims=True)+(self.keys**2).sum(1))
        if self.kernel=='rbf':
            return np.exp(logk)
        k = np.exp((logk-logk.max(-1,keepdims=True))/self.strength)
        return k/k.sum(-1,keepdims=True)

    def weights(self, u):
        k = self.similarity(u)
        return k if self.kernel=='attention' else k@self.inverse

    def reconstruct(self, u, *, shifted=False, anchor=False):
        w = self.weights(u)
        if anchor:
            w -= self.weights(np.zeros((1, self.x.shape[1])))
        return w@self.x, w@(np.roll(self.y, 1, axis=0) if shifted else self.y)


def advance(state, edge, a, c, *, update_history=True, shifted=False, anchor=False):
    v, h = state
    u = (1-c)*v+c*h
    q, t = edge.reconstruct(u, shifted=shifted, anchor=anchor)
    b = a+(1-a)*c
    return t + a*(u-q), (t+b*(h-q) if update_history else b*h)
