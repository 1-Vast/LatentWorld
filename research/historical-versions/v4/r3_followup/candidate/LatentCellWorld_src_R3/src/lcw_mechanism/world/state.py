from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import numpy as np


def finite_array(value, *, ndim=None, name="array") -> np.ndarray:
    out = np.asarray(value, dtype=np.float64)
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {out.shape}")
    if out.size == 0 or not np.isfinite(out).all():
        raise ValueError(f"{name} must be nonempty and finite; missing is not zero")
    return out


def normalized_weights(n: int, weights=None) -> np.ndarray:
    w = np.ones(n, dtype=np.float64) if weights is None else finite_array(weights, ndim=1, name="weights")
    if w.shape != (n,) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be nonnegative, aligned, and have positive total")
    w = w / w.max()
    return w / w.sum()


def _readonly(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class PopulationState:
    """One observed population, not a trajectory. Values [N,K], weights [N].

    coordinate_id includes the TRAIN-fitted transform/program version. A target
    population is only available to fitting/scoring, never prediction features.
    Sampling-balanced data describe that sampling population, not tissue abundance.
    """
    values: np.ndarray
    feature_ids: tuple[str, ...]
    coordinate_id: str
    sample_id: str
    unit_id: str
    weights: np.ndarray | None = None

    def __post_init__(self):
        x = finite_array(self.values, ndim=2, name="population")
        ids = tuple(self.feature_ids)
        if len(ids) != x.shape[1] or len(set(ids)) != len(ids):
            raise ValueError("feature_ids must be unique and exactly aligned")
        if not all(isinstance(s, str) and s for s in ids):
            raise ValueError("feature_ids must be nonempty strings")
        if not self.coordinate_id or not self.sample_id or not self.unit_id:
            raise ValueError("coordinate/sample/independent-unit identifiers are required")
        object.__setattr__(self, "values", _readonly(x))
        object.__setattr__(self, "feature_ids", ids)
        object.__setattr__(self, "weights", _readonly(normalized_weights(len(x), self.weights)))

    def assert_compatible(self, other: "PopulationState") -> None:
        if self.feature_ids != other.feature_ids or self.coordinate_id != other.coordinate_id:
            raise ValueError("Coordinate/feature mismatch: align using a frozen TRAIN transform")


@dataclass(frozen=True)
class PopulationMoments:
    mean: np.ndarray
    covariance: np.ndarray
    second_moment: np.ndarray
    effective_sample_size: float
    n_cells: int


def population_moments(values, weights=None, *, shrinkage: float = 0.0) -> PopulationMoments:
    """Covariance of the empirical probability measure (denominator N, not N-1).

    This is the derivative of the empirical log-partition function. It is not an
    uncertainty estimate across donors. Shrinkage toward the diagonal changes
    the model; fix/tune its coefficient on training/validation data only.
    """
    if isinstance(values, PopulationState):
        if weights is not None:
            raise ValueError("Pass weights in PopulationState, not twice")
        weights, values = values.weights, values.values
    x = finite_array(values, ndim=2, name="values")
    if not 0 <= shrinkage <= 1:
        raise ValueError("shrinkage must be in [0,1]")
    w = normalized_weights(len(x), weights)
    mean = w @ x
    centered = x - mean
    covariance = centered.T @ (w[:, None] * centered)
    covariance = (1 - shrinkage) * covariance + shrinkage * np.diag(np.diag(covariance))
    return PopulationMoments(mean, covariance, covariance + np.outer(mean, mean),
                             float(1 / np.dot(w, w)), len(x))


class FrozenStandardizer:
    """Explicit training-only fit. Zeros in a measured column stay observed zeros."""
    def __init__(self, feature_ids, training_manifest_sha256: str, min_scale: float = 1e-6):
        self.feature_ids = tuple(feature_ids)
        if len(training_manifest_sha256) != 64:
            raise ValueError("A 64-character training manifest SHA-256 is required")
        int(training_manifest_sha256, 16)
        if not np.isfinite(min_scale) or min_scale <= 0:
            raise ValueError("min_scale must be positive")
        self.training_manifest_sha256 = training_manifest_sha256
        self.min_scale = min_scale
        self.mean_ = self.scale_ = None

    def fit(self, training_values, *, split: str):
        if split != "train":
            raise ValueError("Standardizer can only be fitted on train")
        if self.mean_ is not None:
            raise RuntimeError("Already frozen: create a new transform for a new training fold")
        x = finite_array(training_values, ndim=2)
        if x.shape[1] != len(self.feature_ids):
            raise ValueError("Feature count mismatch")
        self.mean_ = _readonly(x.mean(axis=0))
        self.scale_ = _readonly(np.maximum(x.std(axis=0), self.min_scale))
        return self

    @property
    def coordinate_id(self):
        if self.mean_ is None:
            raise RuntimeError("Not fitted")
        payload = {"features": self.feature_ids, "mean": self.mean_.tolist(),
                   "scale": self.scale_.tolist(), "train": self.training_manifest_sha256}
        return "frozen-standardizer:" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def transform(self, values, feature_ids):
        if self.mean_ is None:
            raise RuntimeError("Fit on training data first")
        x = finite_array(values, ndim=2)
        if tuple(feature_ids) != self.feature_ids or x.shape[1] != len(self.feature_ids):
            raise ValueError("Feature order mismatch")
        return (x - self.mean_) / self.scale_

    def inverse_transform(self, values):
        if self.mean_ is None:
            raise RuntimeError("Not fitted")
        x = finite_array(values)
        if x.shape[-1] != len(self.feature_ids):
            raise ValueError("Feature count mismatch")
        return x * self.scale_ + self.mean_
