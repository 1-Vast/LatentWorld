"""Forecast standardized expression by learning conditional departures from the reference drift."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    cross: float = 0.5
    rank: int = 3
    supervised: float = 0.0
    penalty: float = 0.25
    local: float = 0.15
    within: float = 0.0
    agreement: float = 0.0
    gain: float = 1.0
    taper: float = 0.0


ROUNDS = (("cross", 1.0), ("rank", 6), ("supervised", 0.65), ("penalty", 0.06),
          ("local", 0.65), ("within", 0.75), ("agreement", 0.70), ("gain", 0.65),
          ("taper", 0.65), ("rank", 12))


def weights(group):
    _, inverse, count = np.unique(group, return_counts=True, return_inverse=True)
    w = 1.0 / count[inverse]
    return w / w.sum()


def ridge(x, y, group, penalty):
    w = weights(group)
    gram = x.T @ (w[:, None] * x)
    return np.linalg.solve(gram + max(1e-10, penalty * np.trace(gram)) * np.eye(len(gram)),
                           x.T @ (w[:, None] * y))


def views(q, phase, ref):
    # Each cross-plate response subtracts an origin measurement independent of the predictor.
    start, end = {"first": (0, 1), "second": (1, 2), "direct": (0, 2)}[phase]
    pairs = [q["origin_plates"], q["mid_plates"], q["future_plates"]]
    starts = pairs[start]
    ends = pairs[end]
    xx, own, other, ss, gg = [], [], [], [], []
    for i, (a, b) in enumerate(zip(starts, ends)):
        valid_a = np.flatnonzero(np.isfinite(a[:, 0]))
        valid_b = np.flatnonzero(np.isfinite(b[:, 0]))
        for j in valid_a:
            k = 1 - j if len(valid_a) == 2 else j
            # A single observed future can be used on both rows; neither is an independent unit.
            l = j if j in valid_b else valid_b[0]
            m = k if k in valid_b else valid_b[0]
            s = q["stage"][i] + start
            drift = ref[s + end - start] - ref[s]
            xx.append(a[j] - ref[s])
            own.append(b[l] - a[j] - drift)
            other.append(b[m] - a[k] - drift)
            ss.append(s)
            gg.append(q["groups"][i])
    return tuple(map(np.asarray, (xx, own, other, ss, gg)))


def change_axes(data, cfg):
    x, a, b, stage, groups = data
    w = weights(groups)
    if cfg.within:
        a, b = a.copy(), b.copy()
        for g in np.unique(groups):
            for s in np.unique(stage[groups == g]):
                idx = (groups == g) & (stage == s)
                # At least two population trajectories are needed to estimate a within-study contrast.
                if idx.sum() > 2:
                    a[idx] -= cfg.within * a[idx].mean(0)
                    b[idx] -= cfg.within * b[idx].mean(0)
    scatter = a.T @ (w[:, None] * a)
    cross = a.T @ (w[:, None] * b)
    scatter = (1 - cfg.agreement) * scatter + cfg.agreement * (cross + cross.T) / 2
    target = (1 - cfg.cross) * a + cfg.cross * b
    lag = x.T @ (w[:, None] * target)
    predictive = lag.T @ lag
    scatter = ((1 - cfg.supervised) * scatter + cfg.supervised * predictive
               * (max(np.trace(scatter), 1e-12) / max(np.trace(predictive), 1e-12)))
    values, vec = np.linalg.eigh(scatter)
    order = np.flatnonzero(values > max(1e-10, values[-1] * 1e-9))[::-1][:cfg.rank]
    if not len(order):
        return np.empty((x.shape[1], 0)), np.empty(0)
    return vec[:, order], values[order]


def fit(q, base, cfg):
    ref = base["reference"]
    info = {name: views(q, name, ref) for name in ("first", "second", "direct")}
    axes, energy = change_axes(info["first"], cfg)
    model = dict(base, axes=axes, energy=energy)
    for name, (x, own, other, stage, group) in info.items():
        target = ((1 - cfg.cross) * own + cfg.cross * other) @ axes
        pool = ridge(x, target, group, cfg.penalty)
        maps = []
        for s in range(len(ref)):
            take = stage == s
            local = ridge(x[take], target[take], group[take], cfg.penalty) if take.any() else pool
            maps.append((1 - cfg.local) * pool + cfg.local * local)
        scales = ((1 - cfg.taper) + cfg.taper * np.sqrt(energy / energy[0])) if len(energy) else energy
        model[name] = cfg.gain * np.asarray(maps) * scales
    return model


def posterior(model, x):
    ref = model["clock_reference"][:-2]
    delta = (x[:, None] - ref) / model["clock_scale"]
    logp = -np.mean(delta**2, axis=-1) / (2 * model["temperature"])
    p = np.exp(logp - logp.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def predict(model, x, *, middle=None, ablate=False):
    """Only x enters the forecast. A measured middle enables the separately labeled restart."""
    p = posterior(model, x)
    ref, axes = model["reference"], model["axes"]
    out = {"p": p}
    paths = {k: [] for k in ("pred24", "extra24", "open", "direct", "sham", "drift24", "drift48")}
    if middle is not None:
        paths["oracle"] = []
    if ablate:
        paths["no_axis"] = []
    for s in range(p.shape[1]):
        residual = x - ref[s]
        drift = ref[s + 1] - ref[s]
        coef = residual @ model["first"][s]
        extra = coef @ axes.T
        mid = x + drift + extra
        def advance(midpoint):
            return (midpoint + ref[s + 2] - ref[s + 1]
                    + ((midpoint - ref[s + 1]) @ model["second"][s + 1]) @ axes.T)
        paths["pred24"].append(mid)
        paths["extra24"].append(extra)
        paths["open"].append(advance(mid))
        paths["sham"].append(advance(x + drift))
        paths["direct"].append(x + ref[s + 2] - ref[s] + (residual @ model["direct"][s]) @ axes.T)
        paths["drift24"].append(np.broadcast_to(drift, x.shape))
        paths["drift48"].append(np.broadcast_to(ref[s + 2] - ref[s], x.shape))
        if middle is not None:
            paths["oracle"].append(advance(middle))
        if ablate:
            paths["no_axis"].append(advance(mid[:, None] - coef[:, :, None] * axes.T))
    for name, values in paths.items():
        out[name] = np.einsum("ns,sn...->n...", p, np.stack(values))
    out["path_pred24"] = np.stack(paths["pred24"], axis=1)
    out["path_extra24"] = np.stack(paths["extra24"], axis=1)
    return out
