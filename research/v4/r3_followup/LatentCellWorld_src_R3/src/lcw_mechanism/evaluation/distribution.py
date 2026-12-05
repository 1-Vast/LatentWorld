"""Auditable, NumPy-only metrics for UNPAIRED population endpoints.

No row of x is paired with a row of y. All features must use one fixed common
measurement panel. V statistics compare empirical probability measures; U
statistics require independent iid draws and exogenous weights. Neither cell
counts nor Monte Carlo seeds are independent biological replicates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal
import numpy as np


Sampling = Literal["iid", "dependent", "deterministic", "unknown"]


def _population(x, weights=None, feature_mask=None):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1:
        raise ValueError("population must have shape (n_cells, n_features), both nonzero")
    if feature_mask is not None:
        mask = np.asarray(feature_mask)
        if mask.dtype != np.bool_ or mask.shape != (x.shape[1],) or not mask.any():
            raise ValueError("feature_mask must be a nonempty common boolean feature mask")
        x = x[:, mask]
    if not np.isfinite(x).all():
        raise ValueError("nonfinite observed features; do not replace missing genes by zeros")
    w = np.ones(len(x), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(x),) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be finite, nonnegative and have positive total mass")
    # Scaling by max avoids overflow on finite but very large user weights.
    w = w / w.max()
    w = w / w.sum()
    return x, w


def _pair(x, y, x_weights=None, y_weights=None, feature_mask=None):
    if np.ndim(x) != 2 or np.ndim(y) != 2 or np.shape(x)[1] != np.shape(y)[1]:
        raise ValueError("populations must share the same ordered measured feature space")
    xx, wx = _population(x, x_weights, feature_mask)
    yy, wy = _population(y, y_weights, feature_mask)
    return xx, yy, wx, wy


def _squared_distances(x, y):
    # Direct subtraction avoids cancellation when points have a large common offset.
    # Feature chunks also avoid allocating N*M*D at once for RNA panels.
    result = np.zeros((len(x), len(y)), dtype=np.float64)
    for start in range(0, x.shape[1], 32):
        delta = x[:, None, start:start+32] - y[None, :, start:start+32]
        result += np.einsum("ijk,ijk->ij", delta, delta)
    if not np.isfinite(result).all():
        raise FloatingPointError("distance overflow; select a justified training-fixed feature scale")
    return result


def _kernel_expectation(x, y, wx, wy, kernel, block_size=256):
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    total = 0.0
    for i in range(0, len(x), block_size):
        for j in range(0, len(y), block_size):
            k = kernel(x[i:i + block_size], y[j:j + block_size])
            total += float(wx[i:i + block_size] @ k @ wy[j:j + block_size])
    return total


def _u_check(wx, wy, x_sampling, y_sampling, independent_groups, weights_exogenous):
    if x_sampling != "iid" or y_sampling != "iid" or not independent_groups or not weights_exogenous:
        raise ValueError("U estimators require independent iid groups and fixed/exogenous weights; "
                         "centered or coupled generated particles do not satisfy this contract")
    dx, dy = 1 - float(wx @ wx), 1 - float(wy @ wy)
    if dx <= 1e-14 or dy <= 1e-14:
        raise ValueError("U estimators require at least two positive-weight independent observations per group")
    return dx, dy


def energy_distance(x, y, x_weights=None, y_weights=None, *, estimator="v",
                    x_sampling: Sampling = "unknown", y_sampling: Sampling = "unknown",
                    independent_groups=False, weights_exogenous=False,
                    normalize_dimension=True, feature_mask=None, block_size=256):
    """2 E||X-Y|| - E||X-X'|| - E||Y-Y'||; optional /sqrt(d).

    v: exact energy distance between weighted empirical measures (nonnegative).
    u: off-diagonal self sums divided by 1-sum(w_i**2); unbiased only under
       the explicitly checked sampling contract. A U estimate can be negative.
    """
    x, y, wx, wy = _pair(x, y, x_weights, y_weights, feature_mask)
    if estimator not in {"v", "u"}:
        raise ValueError("estimator must be 'v' or 'u'")
    kernel = lambda a, b: np.sqrt(_squared_distances(a, b))
    xy = _kernel_expectation(x, y, wx, wy, kernel, block_size)
    xx = _kernel_expectation(x, x, wx, wx, kernel, block_size)
    yy = _kernel_expectation(y, y, wy, wy, kernel, block_size)
    if estimator == "u":
        dx, dy = _u_check(wx, wy, x_sampling, y_sampling, independent_groups, weights_exogenous)
        xx, yy = xx / dx, yy / dy  # distance diagonal is exactly zero
    value = 2 * xy - xx - yy
    if estimator == "v":
        if value < -1e-10 * max(1.0, xy, xx, yy):
            raise FloatingPointError("negative V energy beyond floating-point tolerance")
        value = max(0.0, value)
    return float(value / np.sqrt(x.shape[1]) if normalize_dimension else value)


def mmd_rbf(x, y, *, bandwidth, x_weights=None, y_weights=None, estimator="v",
            x_sampling: Sampling = "unknown", y_sampling: Sampling = "unknown",
            independent_groups=False, weights_exogenous=False,
            feature_mask=None, block_size=256):
    """Squared MMD using k(x,y)=exp(-||x-y||²/(2 bandwidth²)).

    Bandwidth must be fitted on training data or fixed before the test split.
    This function never refits bandwidth from the populations being scored.
    """
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be positive, finite and fixed before evaluation")
    if estimator not in {"v", "u"}:
        raise ValueError("estimator must be 'v' or 'u'")
    x, y, wx, wy = _pair(x, y, x_weights, y_weights, feature_mask)
    kernel = lambda a, b: np.exp(-_squared_distances(a, b) / (2 * bandwidth ** 2))
    xy = _kernel_expectation(x, y, wx, wy, kernel, block_size)
    xx = _kernel_expectation(x, x, wx, wx, kernel, block_size)
    yy = _kernel_expectation(y, y, wy, wy, kernel, block_size)
    if estimator == "u":
        dx, dy = _u_check(wx, wy, x_sampling, y_sampling, independent_groups, weights_exogenous)
        xx = (xx - float(wx @ wx)) / dx
        yy = (yy - float(wy @ wy)) / dy
    value = xx + yy - 2 * xy
    if estimator == "v":
        if value < -1e-10:
            raise FloatingPointError("negative V MMD² beyond floating-point tolerance")
        value = max(0.0, value)
    return float(value)


def _weighted_w1_1d(x, y, wx, wy):
    """Exact integral |F_x-F_y| for finite weighted one-dimensional measures."""
    order_x, order_y = np.argsort(x), np.argsort(y)
    x, y = x[order_x], y[order_y]
    cx, cy = np.r_[0.0, np.cumsum(wx[order_x])], np.r_[0.0, np.cumsum(wy[order_y])]
    knots = np.unique(np.r_[x, y])
    if len(knots) < 2:
        return 0.0
    fx = cx[np.searchsorted(x, knots[:-1], side="right")]
    fy = cy[np.searchsorted(y, knots[:-1], side="right")]
    return float(np.sum(np.abs(fx - fy) * np.diff(knots)))


def sliced_wasserstein_1(x, y, *, directions, x_weights=None, y_weights=None, feature_mask=None):
    """Mean exact 1-D W1 over a fixed set of unit directions; no equal-N assumption.

    Finite projections are a diagnostic approximation, not a proof that full
    distributions agree. Projection vectors must be fixed before evaluation.
    """
    x, y, wx, wy = _pair(x, y, x_weights, y_weights, feature_mask)
    directions = np.asarray(directions, dtype=np.float64)
    if directions.ndim != 2 or directions.shape[1] != x.shape[1] or len(directions) < 1:
        raise ValueError("directions must have shape (n_projections, measured_features)")
    if not np.isfinite(directions).all() or not np.allclose(np.linalg.norm(directions, axis=1), 1, atol=1e-8):
        raise ValueError("directions must be finite unit vectors")
    return float(np.mean([_weighted_w1_1d(x @ u, y @ u, wx, wy) for u in directions]))


def weighted_moments(x, weights=None, *, covariance="empirical", feature_mask=None):
    """Weighted mean and covariance; empirical divisor=1 is valid for any measure.

    iid_unbiased divides by 1-sum(w²); users must establish independent iid
    observations and exogenous weights. Summary evaluation uses empirical only.
    """
    x, w = _population(x, weights, feature_mask)
    mean = w @ x
    centered = x - mean
    cov = (centered * w[:, None]).T @ centered
    if covariance == "iid_unbiased":
        denominator = 1 - float(w @ w)
        if denominator <= 1e-14:
            raise ValueError("unbiased covariance requires at least two effective observations")
        cov /= denominator
    elif covariance != "empirical":
        raise ValueError("covariance must be empirical or iid_unbiased")
    return mean, cov


def support_diagnostics(x, weights=None, *, lower=0.0, tolerance=1e-8, feature_mask=None):
    """Report, never clip, out-of-support values (e.g. negative log1p counts)."""
    x, w = _population(x, weights, feature_mask)
    if not np.isfinite(lower) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("support bound/tolerance must be finite; tolerance nonnegative")
    bad = x < lower - tolerance
    return {"minimum": float(x.min()),
            "weighted_fraction_values_below_support": float(w @ bad.mean(axis=1)),
            "weighted_fraction_cells_below_support": float(w @ bad.any(axis=1)),
            "within_support": bool(not bad[w > 0].any()), "lower_bound": float(lower),
            "tolerance": float(tolerance), "clipped": False}


@dataclass(frozen=True)
class EvaluationSpec:
    """Geometry fixed on TRAINING data; serialize with to_dict and retain provenance."""
    feature_indices: tuple[int, ...]
    feature_scale: tuple[float, ...]
    bandwidth: float
    directions: tuple[tuple[float, ...], ...]
    training_id: str
    projection_seed: int
    standardize_distances: bool

    @classmethod
    def fit_training(cls, training_x, *, training_id, feature_mask=None,
                     standardize_distances=False, n_projections=64,
                     seed=71, bandwidth_sample_cap=512, split="train"):
        if split != "train" or not isinstance(training_id, str) or not training_id.strip():
            raise ValueError("fit only on a declared training split with an archive/hash identifier")
        if n_projections < 1 or bandwidth_sample_cap < 2:
            raise ValueError("need at least one projection and two bandwidth points")
        original = np.asarray(training_x, dtype=np.float64)
        x, _ = _population(original, feature_mask=feature_mask)
        if len(x) < 2:
            raise ValueError("training bandwidth requires at least two cells")
        indices = tuple(range(original.shape[1])) if feature_mask is None else tuple(np.flatnonzero(feature_mask).tolist())
        scale = np.maximum(np.std(x, axis=0), 1e-6) if standardize_distances else np.ones(x.shape[1])
        rng = np.random.default_rng(seed)
        sample = x[rng.choice(len(x), size=min(bandwidth_sample_cap, len(x)), replace=False)] / scale
        d = np.sqrt(_squared_distances(sample, sample))
        positive = d[np.triu_indices(len(sample), k=1)]
        positive = positive[positive > 0]
        if len(positive) == 0:
            raise ValueError("training population has no nonzero distances; supply a justified geometry explicitly")
        directions = rng.normal(size=(n_projections, x.shape[1]))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        return cls(indices, tuple(scale.tolist()), float(np.median(positive)),
                   tuple(map(tuple, directions.tolist())), training_id, int(seed), bool(standardize_distances))

    def to_dict(self):
        return asdict(self)


def evaluate_populations(prediction, observed, *, spec: EvaluationSpec,
                         prediction_weights=None, observed_weights=None,
                         prediction_sampling: Sampling = "unknown",
                         observed_sampling: Sampling = "unknown", expected_nonnegative=True,
                         centered_shape=True, block_size=256):
    """Evaluate one independent biological unit; aggregate units outside this API.

    Mean/covariance errors use original measured coordinates; distributional
    distances use training-fixed geometry. Centered Energy intentionally discards
    location and must remain a secondary shape diagnostic. No p-values or cell-level
    confidence intervals are produced.
    """
    indices = np.asarray(spec.feature_indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) < 1 or (indices < 0).any() or len(set(indices.tolist())) != len(indices):
        raise ValueError("spec feature_indices must be unique nonnegative indices")
    if prediction_sampling not in {"iid", "dependent", "deterministic", "unknown"} or observed_sampling not in {"iid", "dependent", "deterministic", "unknown"}:
        raise ValueError("unknown sampling descriptor")
    if np.ndim(prediction) != 2 or np.ndim(observed) != 2 or np.shape(prediction)[1] != np.shape(observed)[1] or indices.max() >= np.shape(prediction)[1]:
        raise ValueError("same original ordered feature space required")
    x, y, wx, wy = _pair(np.asarray(prediction)[:, indices], np.asarray(observed)[:, indices], prediction_weights, observed_weights)
    scale = np.asarray(spec.feature_scale, dtype=np.float64)
    if scale.shape != (x.shape[1],) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("invalid fixed feature scale")
    mx, cx = weighted_moments(x, wx)
    my, cy = weighted_moments(y, wy)
    gx, gy = x / scale, y / scale
    values = {"mean_rmse": float(np.sqrt(np.mean((mx - my) ** 2))),
              "covariance_rmse": float(np.sqrt(np.mean((cx - cy) ** 2))),
              "variance_rmse": float(np.sqrt(np.mean((np.diag(cx) - np.diag(cy)) ** 2))),
              "energy_v": energy_distance(gx, gy, wx, wy, block_size=block_size),
              "mmd2_v": mmd_rbf(gx, gy, bandwidth=spec.bandwidth, x_weights=wx, y_weights=wy, block_size=block_size),
              "sliced_w1": sliced_wasserstein_1(gx, gy, directions=spec.directions, x_weights=wx, y_weights=wy)}
    if centered_shape:
        values["centered_energy_v_diagnostic"] = energy_distance((x-mx)/scale, (y-my)/scale, wx, wy, block_size=block_size)
    support = {"prediction": support_diagnostics(x, wx), "observed": support_diagnostics(y, wy)} if expected_nonnegative else None
    invalid_support = support is not None and not all(v["within_support"] for v in support.values())
    return {"metrics": values, "support": support,
            "metadata": {"n_prediction": len(x), "n_observed": len(y), "n_features": x.shape[1],
                         "prediction_weight_ess": float(1 / (wx @ wx)), "observed_weight_ess": float(1 / (wy @ wy)),
                         "prediction_sampling": prediction_sampling, "observed_sampling": observed_sampling,
                         "statistical_status": "empirical_measure_comparison_only",
                         "biological_validity": "outside_declared_support" if invalid_support else "not_established_by_distribution_scores",
                         "unbiased_population_estimator": False, "biological_replicates": 1,
                         "geometry_training_id": spec.training_id,
                         "centered_energy_is_secondary": bool(centered_shape),
                         "notes": ["Use paired independent biological-unit comparisons; cells and seeds are not biological replicates.",
                                   "V-statistic finite-sample bias changes with N and with dependence among generated particles.",
                                   "Feature panels, sample budgets, geometry and projection seeds must match across arms.",
                                   "OT/empirical-distribution agreement does not establish true cell pairing or a causal mechanism."]}}
