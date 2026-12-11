from __future__ import annotations
import numpy as np
from lcw_mechanism.world.state import finite_array, normalized_weights


class ContrastRidge:
    """Non-neural matched information control with exact zero reference response."""
    def __init__(self, alpha=1e-3):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha, self.coef_ = float(alpha), None

    def fit(self, features, target_delta, *, split="train", sample_weights=None):
        if split != "train" or self.coef_ is not None:
            raise ValueError("Fit once on train")
        x, y = finite_array(features, ndim=2), finite_array(target_delta, ndim=2)
        if len(x) != len(y):
            raise ValueError("Population rows differ")
        w = normalized_weights(len(x), sample_weights)
        self.scale_ = np.maximum(np.sqrt(w @ (x * x)), 1e-6)
        z = (x / self.scale_) * np.sqrt(w[:, None])
        y = y * np.sqrt(w[:, None])
        # No intercept: f(state, zero action contrast) is exactly zero.
        if z.shape[1] <= len(z):
            self.coef_ = np.linalg.solve(z.T @ z + self.alpha * np.eye(z.shape[1]), z.T @ y)
        else:
            self.coef_ = z.T @ np.linalg.solve(z @ z.T + self.alpha * np.eye(len(z)), y)
        return self

    def predict(self, features):
        if self.coef_ is None:
            raise RuntimeError("Fit first")
        x = finite_array(features, ndim=2)
        if x.shape[1] != len(self.scale_):
            raise ValueError("Feature dimension differs")
        return (x / self.scale_) @ self.coef_


def contrast_features(means, actions, *, covariances=None, contexts=None):
    mean = finite_array(means, ndim=2)
    q = finite_array(actions, ndim=2)
    if len(mean) != len(q):
        raise ValueError("Input rows differ")
    pieces = [np.ones((len(q), 1)), mean]
    if covariances is not None:
        cov = finite_array(covariances, ndim=3)
        if cov.shape != (len(q), mean.shape[1], mean.shape[1]):
            raise ValueError("Covariance dimensions differ")
        pieces.append(cov[:, np.triu_indices(mean.shape[1])[0], np.triu_indices(mean.shape[1])[1]])
    if contexts is not None:
        c = finite_array(contexts, ndim=2)
        if len(c) != len(q):
            raise ValueError("Context rows differ")
        pieces.append(c)
    s = np.column_stack(pieces)
    return (q[:, :, None] * s[:, None, :]).reshape(len(q), -1)


class ContrastKernelRidge:
    """RBF KRR on the SAME state/action information, with reference contrast.

    Kernel k_D((s,a),(t,b)) = k(s,a;t,b)-k(s,a;t,0)
                              -k(s,0;t,b)+k(s,0;t,0).
    This PSD difference-feature kernel gives exact null response at a=0. It is
    a strong nonlinear competitor, not an identified mechanism.
    """
    def __init__(self, alpha=1e-3, bandwidth_multiplier=1.0):
        if not np.isfinite(alpha) or not np.isfinite(bandwidth_multiplier) or alpha <= 0 or bandwidth_multiplier <= 0:
            raise ValueError("Positive hyperparameters required")
        self.alpha, self.multiplier, self.coef_ = alpha, bandwidth_multiplier, None

    def _kernel(self, x, y):
        d = np.maximum(0, (x*x).sum(1)[:,None] + (y*y).sum(1)[None,:] - 2*x@y.T)
        return np.exp(-d / (2*self.bandwidth_**2))

    def _contrast_kernel(self, x, x0, y, y0):
        return self._kernel(x, y)-self._kernel(x, y0)-self._kernel(x0, y)+self._kernel(x0, y0)

    def _encode(self, states, actions):
        s, q = finite_array(states, ndim=2), finite_array(actions, ndim=2)
        if len(s) != len(q) or s.shape[1] != self.sdim_ or q.shape[1] != self.adim_:
            raise ValueError("State/action feature dimensions differ")
        x = (np.column_stack([s, q])-self.mean_)/self.scale_
        x0 = (np.column_stack([s, np.zeros_like(q)])-self.mean_)/self.scale_
        return x, x0

    def fit(self, states, actions, delta, *, split="train", sample_weights=None):
        if split != "train" or self.coef_ is not None:
            raise ValueError("Fit once on training populations")
        s, q, y = finite_array(states, ndim=2), finite_array(actions, ndim=2), finite_array(delta, ndim=2)
        if not (len(s) == len(q) == len(y)):
            raise ValueError("Rows must correspond to populations")
        self.sdim_, self.adim_ = s.shape[1], q.shape[1]
        raw = np.column_stack([s, q])
        w = normalized_weights(len(s), sample_weights)
        self.mean_ = w @ raw
        self.scale_ = np.maximum(np.sqrt(w @ ((raw-self.mean_)**2)), 1e-6)
        self.x_, self.x0_ = self._encode(s, q)
        d = np.sqrt(np.maximum(0, ((self.x_[:,None]-self.x_[None,:])**2).sum(-1)))
        positive = d > 1e-10
        nonzero = d[positive]
        pair_weights = np.outer(w,w)[positive]
        if len(nonzero) and pair_weights.sum() > 0:
            order=np.argsort(nonzero)
            chosen=np.searchsorted(np.cumsum(pair_weights[order]),0.5*pair_weights.sum())
            median=nonzero[order[min(chosen,len(order)-1)]]
        else:
            median=1.0
        self.bandwidth_ = float(median) * self.multiplier
        gram = self._contrast_kernel(self.x_, self.x0_, self.x_, self.x0_)
        gram = (gram+gram.T)/2
        sw=np.sqrt(w)
        self.coef_ = sw[:,None]*np.linalg.solve(sw[:,None]*gram*sw[None,:] + self.alpha*np.eye(len(gram)), sw[:,None]*y)
        return self

    def predict(self, states, actions):
        if self.coef_ is None:
            raise RuntimeError("Fit first")
        x, x0 = self._encode(states, actions)
        return self._contrast_kernel(x, x0, self.x_, self.x0_) @ self.coef_
