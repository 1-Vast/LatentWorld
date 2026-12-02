"""Closed population-state transitions for two archived developmental schedules."""
from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class Options:
    retain: float = 1.
    stage: bool = False
    days: bool = False
    spread: bool = False
    clock: bool = False
    lowrank: bool = False
    cap: bool = False
    oof: bool = False
    kernel: bool = False
    memory: bool = False


CHANGES = [dict(retain=.7), dict(stage=True), dict(days=True), dict(spread=True), dict(clock=True),
           dict(lowrank=True), dict(cap=True), dict(oof=True), dict(kernel=True), dict(memory=True)]


def splits(groups):
    ordered = sorted(set(groups), key=lambda g: sha256(g.encode()).digest())
    return np.array([ordered.index(g) % 4 for g in groups])


class Transition:
    def __init__(self, history, days, ridge, opt, extra=None):
        self.opt = opt
        self.mean = history.mean(0)
        self.times = (days - days[0]) / np.diff(days).mean()
        self.dt = np.diff(self.times) if opt.days else np.ones(len(days) - 1)
        n, stages, genes = history.shape
        centered = history - self.mean
        if opt.lowrank:
            self.basis = np.linalg.svd(centered.reshape(-1, genes), full_matrices=False)[2][:16].T
        else:
            self.basis = np.eye(genes)
        z = centered @ self.basis
        radius = np.linalg.norm(z, axis=2)
        self.limit = np.quantile(radius, .95, axis=0)
        spread = np.sqrt(np.mean(radius ** 2, axis=0))
        self.keep = opt.retain ** self.dt
        if opt.spread:
            self.keep *= np.clip(spread[1:] / spread[:-1], .5, 1.5)

        # This probe is learned from training histories only, including their target stages.
        centered_all = (history - self.mean.mean(0)).reshape(-1, genes) @ self.basis
        calendar = np.tile(self.times - self.times.mean(), n)
        self.axis = np.linalg.solve(centered_all.T @ centered_all + ridge * np.eye(z.shape[-1]),
                                    centered_all.T @ calendar)
        self.clock_scale = max(np.std(z[:, 0] @ self.axis), .05)
        source, target, early, phase = [], [], [], []
        for k in range(stages - 1):
            source.append(z[:, k])
            target.append(z[:, k + 1])
            early.append(z[:, 0])
            phase.append(np.full(n, k))
        if extra is not None:
            for k in range(1, stages - 1):
                source.append(self.encode(extra[:, k - 1], k))
                target.append(z[:, k + 1])
                early.append(z[:, 0])
                phase.append(np.full(n, k))
        current, future, first, phase = map(np.concatenate, (source, target, early, phase))
        lag = self.offset(first) * np.exp(-self.times[phase])
        self.features = self.design(current, first, lag, phase)
        rhs = (future - self.keep[phase, None] * current) / self.dt[phase, None]
        gram = self.features @ self.features.T
        if opt.kernel:
            distances = cdist(self.features, self.features, 'sqeuclidean')
            self.band = max(np.median(distances[np.triu_indices(len(distances), 1)]), 1e-10)
            self.amp = .1 * max(np.median(np.diag(gram)), 1e-10)
            gram += self.amp * np.exp(-distances / self.band)
        self.dual = np.linalg.solve(gram + ridge * np.eye(len(gram)), rhs)

    def encode(self, obs, k):
        return (obs - self.mean[k]) @ self.basis

    def offset(self, z):
        return np.clip(z @ self.axis / self.clock_scale, -3., 3.)

    def design(self, z, first, lag, phase):
        features = [z]
        if self.opt.stage:
            features.extend(.5 * z * (phase == k)[:, None] for k in range(len(self.dt)))
        if self.opt.clock:
            features.extend((lag[:, None], .5 * z * lag[:, None]))
        if self.opt.memory:
            features.append(.5 * first)
        return np.column_stack(features)

    def step(self, z, first, lag, k):
        f = self.design(z, first, lag, np.full(len(z), k))
        cross = f @ self.features.T
        if self.opt.kernel:
            cross += self.amp * np.exp(-cdist(f, self.features, 'sqeuclidean') / self.band)
        moved = self.keep[k] * z + self.dt[k] * (cross @ self.dual)
        if self.opt.cap:
            norm = np.maximum(np.linalg.norm(moved, axis=1), 1e-12)
            moved *= np.minimum(1., self.limit[k + 1] / norm)[:, None]
        return moved

    def path(self, initial, *, reset=None, order=None, erase=False):
        first = self.encode(initial, 0)
        z, lag = first, self.offset(first)
        predictions, offsets = [], [lag]
        for k in range(len(self.dt)):
            if k == len(self.dt) - 1:
                if reset is not None:
                    z = self.encode(reset, k)
                    lag = self.offset(z)
                if order is not None:
                    z, lag = z[order], lag[order]
                if erase:
                    z, lag = np.zeros_like(z), np.zeros_like(lag)
            z = self.step(z, first, lag, k)
            lag = lag * np.exp(self.times[k] - self.times[k + 1])
            predictions.append(self.mean[k + 1] + z @ self.basis.T)
            offsets.append(lag)
        return np.stack(predictions, 1), np.stack(offsets, 1)


def fit(history, days, ridge, options, groups):
    extra = None
    if options.oof:
        folds = splits(groups)
        extra = np.empty_like(history[:, 1:])
        for f in np.unique(folds):
            held = folds == f
            model = Transition(history[~held], days, ridge, replace(options, oof=False))
            extra[held] = model.path(history[held, 0])[0]
    return Transition(history, days, ridge, options, extra)
