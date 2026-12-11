"""PCA residual successor with optional additive, observed conditioning."""

from dataclasses import dataclass, replace

import numpy as np


def condition_design(size, condition):
    if condition is None:
        return np.ones((size, 1))
    condition = np.asarray(condition, dtype=float)
    if condition.ndim != 2 or len(condition) != size:
        raise ValueError("condition must be a [rows, features] array")
    return np.column_stack((np.ones(size), condition))


def ridge_shared(source, target, condition, ridge):
    """Fit an additive condition mean and common slopes around that mean."""
    offset_fit = np.linalg.pinv(condition)
    mean_source = offset_fit @ source
    mean_target = offset_fit @ target
    x = source - condition @ mean_source
    y = target - condition @ mean_target
    if x.shape[1] <= len(x):
        gram = x.T @ x + ridge * np.eye(x.shape[1])
        slope = np.linalg.solve(gram, x.T @ y)
    else:
        gram = x @ x.T + ridge * np.eye(len(x))
        slope = x.T @ np.linalg.solve(gram, y)
    return mean_source, mean_target, slope


@dataclass(frozen=True)
class PCASuccessor:
    center: np.ndarray
    basis: np.ndarray
    mean_source: np.ndarray
    mean_delta: np.ndarray
    slope: np.ndarray
    shrink: float

    @classmethod
    def fit(cls, source, target, condition=None, *, rank=16, ridge=1., shrink=.5):
        source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
        if source.ndim != 2 or source.shape != target.shape or min(source.shape) == 0:
            raise ValueError("source and target must be matching nonempty [rows, genes] arrays")
        if rank < 1 or ridge <= 0 or not 0 <= shrink <= 1:
            raise ValueError("require positive rank and ridge, and shrink in [0,1]")
        center = source.mean(0)
        basis = np.linalg.svd(source - center, full_matrices=False)[2][:rank].T
        encoded = (source - center) @ basis
        design = condition_design(len(source), condition)
        mean_source, mean_delta, slope = ridge_shared(encoded, (target - source) @ basis, design, ridge)
        return cls(center, basis, mean_source, mean_delta, slope, shrink)

    def encode(self, state):
        return (np.asarray(state) - self.center) @ self.basis

    def decode(self, latent):
        return self.center + np.asarray(latent) @ self.basis.T

    def with_shrink(self, shrink):
        return replace(self, shrink=shrink)

    def step(self, source, condition=None):
        source = np.asarray(source)
        design = condition_design(len(source), condition)
        centered = self.encode(source) - design @ self.mean_source
        change = design @ self.mean_delta + self.shrink * (centered @ self.slope)
        return source + change @ self.basis.T
