"""Frozen RNA-only Beta stage encoder. Inputs are already normalized, in saved gene order."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, digamma, expit
from scipy.spatial.distance import cdist
from scipy.stats import beta


class Clock:
    def __init__(self, weights):
        self.w = weights

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(dict(z))

    def encode(self, rna, observed=None):
        x = np.asarray(rna, dtype=float)
        valid = np.isfinite(x) if observed is None else np.asarray(observed, bool) & np.isfinite(x)
        if x.shape != valid.shape or x.shape[-1] != len(self.w["gene"]):
            raise ValueError("Input and mask must match the frozen gene panel.")
        if not valid.any(axis=-1).all():
            raise ValueError("Each query requires at least one observed gene.")
        standardized = (np.where(valid, x, self.w["center"]) - self.w["center"]) / self.w["scale"]
        pcs = (standardized @ self.w["basis"]) / self.w["pcscale"]
        return np.concatenate([np.ones((*x.shape[:-1], 1)), pcs], axis=-1)

    def __call__(self, rna, observed=None):
        design = self.encode(rna, observed)
        mean = .01 + .98 * expit(design @ self.w["wm"])
        conc = np.exp(np.clip(design @ self.w["wc"], -1., 8.)) * self.w["multiplier"]
        return mean, mean * (1. - mean) / (1. + conc), mean * conc, (1. - mean) * conc

    def distance(self, rna):
        z = self.encode(rna)[..., 1:]
        return cdist(z.reshape(-1, z.shape[-1]), self.w["reference"]).min(1).reshape(z.shape[:-1])

    def save(self, path):
        np.savez_compressed(path, **self.w)


def prepare(x, genes):
    center = x.mean(0)
    scale = np.maximum(.05, x.std(0))
    normalized = (x - center) / scale
    basis = np.linalg.svd(normalized, full_matrices=False)[2][:12].T
    pcscale = np.maximum(.05, (normalized @ basis).std(0))
    ref = normalized @ basis / pcscale
    # Blockwise nearest-neighbor distances avoid a square array for cell-level clocks.
    distances = []
    for start in range(0, len(ref), 256):
        d = cdist(ref[start:start + 256], ref)
        d[np.arange(len(d)), start + np.arange(len(d))] = np.inf
        distances.extend(d.min(1))
    return dict(center=center, scale=scale, basis=basis, pcscale=pcscale, gene=genes,
                reference=ref, threshold=np.quantile(distances, .9), multiplier=1.)


def learn(reference, x, y, round_id):
    model = Clock(dict(reference))
    design = model.encode(x)
    if round_id >= 4:
        valid = np.random.default_rng(937).random(x.shape) >= .25
        design = np.concatenate([design, model.encode(x, valid)])
        y = np.tile(y, 2)
    width = design.shape[1]
    cwidth = 0 if round_id == 1 else 1 if round_id == 2 else width
    prior = np.zeros(width + cwidth)
    if cwidth:
        prior[width] = np.log(12)
    log_y, log_1y = np.log(y), np.log1p(-y)

    def objective(params):
        wm = params[:width]
        s = expit(design @ wm)
        mu = .01 + .98 * s
        eta = design[:, :cwidth] @ params[width:] if cwidth else np.full(len(mu), np.log(12))
        k = np.exp(np.clip(eta, -1., 8.))
        a, b = mu * k, (1. - mu) * k
        losses = betaln(a, b) - (a - 1.) * log_y - (b - 1.) * log_1y
        common = digamma(k)
        da, db = digamma(a) - common - log_y, digamma(b) - common - log_1y
        dm = design.T @ ((da - db) * k * .98 * s * (1. - s))
        dc = design[:, :cwidth].T @ ((da * a + db * b) * (eta > -1.) * (eta < 8.))
        delta = params - prior
        # Penalize large log-slope and concentration departures from the common reference.
        reg = .02
        return losses.mean() + .5 * reg * (delta @ delta), np.r_[dm, dc] / len(mu) + reg * delta

    result = minimize(objective, prior, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-10})
    if not result.success and result.nit >= 400:
        print("Beta head continuing same source fit after 400 iterations", flush=True)
        result = minimize(objective, result.x, jac=True, method="L-BFGS-B",
                          options={"maxiter": 4000, "maxls": 80, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    model.w["wm"] = result.x[:width]
    model.w["wc"] = np.zeros(width)
    if cwidth:
        model.w["wc"][:cwidth] = result.x[width:]
    else:
        model.w["wc"][0] = np.log(12.)
    return model


def calibrate(model, x, y):
    new = Clock(dict(model.w))
    _, _, a, b = new(x)
    score = lambda log_scale: -beta.logpdf(y, a * np.exp(log_scale), b * np.exp(log_scale)).mean()
    best = minimize_scalar(score, bounds=(-4., 4.), method="bounded")
    new.w["multiplier"] = np.exp(best.x)
    return new
