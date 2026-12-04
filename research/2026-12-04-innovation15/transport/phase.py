"""Compare sequential phase offsets with matched origin-to-future predictors."""
from functools import lru_cache

import numpy as np


CARRY = (0.0, 0.25, 0.5, 0.75, 1.0)
GAIN = (0.0, 0.25, 0.5, 1.0)
PENALTY = (0.01, 0.1, 1.0, 10.0)


def error(pred, target):
    return float(np.sqrt(((pred - target) ** 2).mean(axis=1)).mean())


def reference_parts(train):
    ref = train.mean(axis=0)
    early, late = np.diff(ref, axis=0)
    curve = late - early
    velocity = np.stack([early - 0.5 * curve, early + 0.5 * curve, early + 1.5 * curve])
    trend = np.stack([early, late], axis=1)
    dist = ((trend[:, None] - trend[None]) ** 2).sum(axis=2)
    positive = dist[dist > 0]
    bandwidth = np.median(positive) / 4 if len(positive) else 1.0
    neighbors = np.exp(-dist / max(bandwidth, 1e-10))
    stages = (early >= 0).astype(int) * 2 + (late >= 0)
    individual_curves = np.diff(train, n=2, axis=1)[:, 0]
    agreement = np.abs(individual_curves.mean(0)) / np.maximum(np.abs(individual_curves).mean(0), 1e-10)
    return ref, velocity, neighbors, stages, agreement


def offsets(residual, direction, parts, level):
    _, _, neighbors, stages, agreement = parts
    if level == 1:
        kernel = np.ones_like(neighbors)
    elif level == 2:
        kernel = (stages[:, None] == stages[None]).astype(float)
    elif level == 3:
        kernel = np.eye(len(direction))
    else:
        kernel = neighbors
    kernel = kernel / kernel.sum(axis=1, keepdims=True)
    norm = kernel @ direction**2 + 0.25 * np.mean(direction**2)
    shift = ((residual * direction) @ kernel.T) / np.maximum(norm, 1e-10)
    if level >= 5:
        shift *= agreement
    if level >= 6:
        shift = np.clip(shift, -0.5, 0.5)
    return shift


def calibration(train, carry, parts):
    """Estimate each segment's shrinkage on training trajectories left out of its reference."""
    numer = np.zeros((2, train.shape[-1]))
    denom = np.zeros_like(numer)
    for i, sample in enumerate(train):
        others = np.delete(train, i, axis=0)
        sub = reference_parts(others)
        ref, velocity = sub[:2]
        residual = sample[0] - ref[0]
        mid_base = ref[1] + carry * residual
        first = offsets(residual[None], velocity[0], sub, 7)[0] * (velocity[1] - velocity[0])
        mid = mid_base + first
        second = offsets((mid - ref[1])[None], velocity[1], sub, 7)[0] * (velocity[2] - velocity[1])
        changes = np.stack([first, second])
        targets = np.stack([sample[1] - mid_base, sample[2] - (mid + ref[2] - ref[1])])
        numer += changes * targets
        denom += changes**2
    kernel = parts[2] / parts[2].sum(axis=1, keepdims=True)
    return np.clip((numer @ kernel.T) / np.maximum(denom @ kernel.T, 1e-10), 0, 1)


def rollout(x, parts, level, carry, gain, calibrated):
    ref, velocity = parts[:2]
    residual = x - ref[0]
    initial = offsets(residual, velocity[0], parts, level)
    mid = ref[1] + carry * residual + gain * calibrated[0] * initial * (velocity[1] - velocity[0])
    after = offsets(mid - ref[1], velocity[1], parts, level) if level >= 7 else initial
    final = mid + ref[2] - ref[1] + gain * calibrated[1] * after * (velocity[2] - velocity[1])
    return final, mid


def direct_basis(x, train, kind):
    deviation = train[:, 0] - train[:, 0].mean(axis=0)
    change = train[:, 2] - train[:, 0]
    if kind // 2 == 0:
        metric = np.ones(x.shape[-1])
    elif kind // 2 == 1:
        metric = np.abs(change.mean(axis=0)) + 0.2
    elif kind // 2 == 2:
        metric = 1.0 / (0.2 + np.sqrt((deviation**2).mean(axis=0)))
    else:
        metric = np.abs(np.diff(train.mean(axis=0), n=2, axis=0)[0]) + 0.2
    query = (x - train[:, 0].mean(axis=0)) * metric
    data = deviation * metric
    if kind % 2 == 0:
        return query @ data.T
    distances = ((data[:, None] - data[None])**2).sum(axis=2)
    positive = distances[distances > 0]
    scale = np.median(positive) if len(positive) else 1.0
    return np.exp(-((query[:, None] - data[None])**2).sum(axis=2) / max(scale, 1e-10))


def solve_dual(gram, target, penalty):
    norm = max(np.trace(gram) / len(gram), 1e-10)
    return np.linalg.solve(gram + penalty * norm * np.eye(len(gram)), target)


def direct(train, x, kind, carry, penalty):
    ref = train.mean(axis=0)
    gram = direct_basis(train[:, 0], train, kind)
    query = direct_basis(x, train, kind)
    dx = train[:, 0] - ref[0]
    output = []
    for k in (2, 1):
        residual = (train[:, k] - ref[k]) - carry * dx
        output.append(ref[k] + carry * (x - ref[0]) + query @ solve_dual(gram, residual, penalty))
    return tuple(output)


def paired_ridge(train, x, share, carry, penalty):
    ref = train.mean(axis=0)
    z = train - ref
    inputs = np.concatenate([z[:, 0], z[:, 1]])
    changes = np.concatenate([z[:, 1], z[:, 2]]) - carry * inputs
    tasks = np.repeat([0, 1], len(train))
    gram = (inputs @ inputs.T) * np.where(tasks[:, None] == tasks[None], 1, share)
    coeff = solve_dual(gram, changes, penalty)
    h = x - ref[0]
    states = []
    for step in (0, 1):
        h = carry * h + ((h @ inputs.T) * np.where(tasks == step, 1, share)) @ coeff
        states.append(ref[step + 1] + h)
    return states[1], states[0]


class StudyForecast:
    def __init__(self, train, dev_x, dev_y, query):
        self.train = np.asarray(train, float)
        self.x = np.concatenate([dev_x, query])
        self.n = len(dev_x)
        self.dev_y = dev_y
        self.parts = reference_parts(self.train)

    @lru_cache(maxsize=None)
    def learned_gains(self, carry):
        return calibration(self.train, carry, self.parts)

    @lru_cache(maxsize=None)
    def trial(self, family, index):
        best = None
        scales = GAIN if family == "phase" else PENALTY
        for scale in scales:
            for carry in CARRY:
                if family == "phase":
                    factors = self.learned_gains(carry) if index == 8 else (1.0, 1.0)
                    y, mid = rollout(self.x, self.parts, index, carry, scale, factors)
                elif family == "direct":
                    y, mid = direct(self.train, self.x, index, carry, scale)
                else:
                    y, mid = paired_ridge(self.train, self.x, index, carry, scale)
                score = error(y[:self.n], self.dev_y)
                if best is None or score < best[0] - 1e-12:
                    best = (score, y[self.n:], mid[self.n:],
                            dict(family=family, index=index, carry=carry, scale=scale, dev=score))
        return best

    def get(self, method):
        if method == "selected":
            trials = [self.trial("phase", k) for k in range(1, 9)]
        elif method == "direct_sweep":
            trials = [self.trial("direct", k) for k in range(8)]
        elif method == "lupts":
            trials = [self.trial("paired", 0.0)]
        elif method == "shared_stage":
            trials = [self.trial("paired", k) for k in (0.0, 0.25, 0.5, 0.75, 1.0)]
        elif method == "carry":
            ref = self.parts[0]
            trials = []
            for c in CARRY:
                y = ref[2] + c * (self.x - ref[0])
                mid = ref[1] + c * (self.x - ref[0])
                d = error(y[:self.n], self.dev_y)
                trials.append((d, y[self.n:], mid[self.n:], dict(carry=c, dev=d)))
        elif isinstance(method, int) and 1 <= method <= 8:
            trials = [self.trial("phase",method)]
        else:
            raise ValueError(f"Unsupported model {method}")
        best = trials[0]
        for row in trials[1:]:
            if row[0] < best[0] - 1e-12:
                best = row
        return best[1:]


def transform_middle(train, seed=None):
    modified = np.array(train, copy=True)
    linear = (train[:, 0] + train[:, 2]) / 2
    if seed is None:
        modified[:, 1] = linear
    else:
        order = np.random.default_rng(seed).permutation(train.shape[-1])
        modified[:, 1] = linear + (train[:, 1] - linear)[:, order]
    return modified


def fit_predict(train, dev_x, dev_y, query, method="selected"):
    if method == "shuffled":
        train = transform_middle(train, 7741)
        method = "selected"
    if method == "linear_mid":
        train = transform_middle(train)
        method = "selected"
    return StudyForecast(train, dev_x, dev_y, query).get(method)
