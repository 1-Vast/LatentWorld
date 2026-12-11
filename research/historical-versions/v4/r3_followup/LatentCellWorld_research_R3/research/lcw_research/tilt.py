"""Finite-support and Gaussian exponential-tilt research diagnostics.

No cell pairing, physical-time dynamics, neural EBM, or causal identification is
assumed. ``fit_training_field`` uses an observed TRAINING target mean; it is a
diagnostic estimator, not a valid test-time action-to-field predictor. A separate
model must predict fields from source/action/context without test outcomes.

All covariance matrices returned here are probability-weighted population
covariances (the exact Hessian of log Z), not unbiased N-1 sample estimates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog, minimize
from scipy.sparse import eye, hstack
from scipy.special import logsumexp


def _jsonable(value: Any) -> Any:
    """Convert diagnostics to strict-JSON values, including undefined conditions."""
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


@dataclass
class TiltResult:
    weights: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    log_partition: float
    effective_sample_size: float
    reference_effective_sample_size: float
    ess_fraction_of_support: float
    importance_ess_fraction: float
    maximum_weight: float
    support_count: int
    affine_rank: int
    covariance_rank: int
    covariance_condition_number: float
    covariance_eigenvalues: np.ndarray
    field_identifiable: bool
    support_policy: str = "reweights_observed_reference_support_only"

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class HullResult:
    status: str
    affine_rank: int
    dimension: int
    support_count: int
    affine_residual: float
    relative_interior_margin: float | None
    solver_message: str

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class FieldFitResult:
    field: np.ndarray | None
    tilt: TiltResult | None
    status: str
    optimizer_success: bool
    optimization_converged: bool
    field_identifiable: bool
    well_conditioned: bool
    exact_moment_match: bool
    gradient_inf_norm: float | None
    mean_error_l2: float | None
    iterations: int
    objective: float | None
    ridge: float
    hull: HullResult
    limitations: tuple[str, ...]
    data_role: str = "train"

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class GaussianTiltResult:
    mean: np.ndarray
    covariance: np.ndarray
    log_partition: float
    minimum_precision_eigenvalue: float
    precision_condition_number: float
    support_policy: str = "continuous_gaussian_support_assumption"

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def _states_and_weights(states: np.ndarray, base_weights: np.ndarray | None):
    x = np.asarray(states, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.all(np.isfinite(x)):
        raise ValueError("states must be a nonempty finite array of shape (N, K)")
    n, _ = x.shape
    if base_weights is None:
        r = np.full(n, 1.0 / n)
    else:
        r = np.asarray(base_weights, dtype=np.float64)
        if r.shape != (n,) or not np.all(np.isfinite(r)) or np.any(r < 0):
            raise ValueError("base_weights must be finite nonnegative values of shape (N,)")
        scale = float(np.max(r))
        if scale <= 0:
            raise ValueError("at least one base weight must be positive")
        originally_positive = r > 0
        # Scaling first avoids overflow in the sum of large finite weights.
        r = r / scale
        r = r / np.sum(r)
        if np.any(originally_positive & (r == 0)):
            raise ValueError("base-weight dynamic range would erase positive reference support")
    return x, r, r > 0


def _field(field: np.ndarray, k: int) -> np.ndarray:
    h = np.asarray(field, dtype=np.float64)
    if h.shape != (k,) or not np.all(np.isfinite(h)):
        raise ValueError("field must be a finite array of shape (K,)")
    return h


def _affine_basis(x: np.ndarray, rank_rtol: float):
    # A reference row avoids inventing affine variation by summing identical
    # floating-point values such as 0.1 into a slightly different mean.
    center = x[0].copy()
    centered = x - center
    if not np.all(np.isfinite(centered)):
        raise ValueError("states exceed the safe floating-point scale")
    _, s, vh = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.sum(s > rank_rtol * s[0])) if len(s) and s[0] > 0 else 0
    return center, vh[:rank].T, rank


def _covariance_summary(covariance: np.ndarray, rank_rtol: float):
    eig = np.linalg.eigvalsh(covariance)
    largest = max(float(eig[-1]), 0.0)
    threshold = rank_rtol * largest
    rank = int(np.sum(eig > threshold)) if largest > 0 else 0
    condition = float(largest / eig[0]) if rank == len(eig) else float("inf")
    return eig, rank, condition


def finite_support_tilt(
    states: np.ndarray,
    field: np.ndarray,
    base_weights: np.ndarray | None = None,
    *,
    rank_rtol: float = 1e-10,
) -> TiltResult:
    """Reweight reference points by exp(m_i @ field); never create new points.

    ``log_partition`` uses normalized base weights, so it is exactly zero at a
    zero field. Zero reference probabilities remain zero. The ordinary ESS is
    1/sum(w_i**2). ``importance_ess_fraction`` is
    1/sum(w_i**2/r_i), equals one at the reference distribution, and measures
    density-ratio concentration relative to a nonuniform reference.
    """
    if not np.isfinite(rank_rtol) or rank_rtol <= 0:
        raise ValueError("rank_rtol must be finite and positive")
    x, r, active = _states_and_weights(states, base_weights)
    h = _field(field, x.shape[1])
    xa, ra = x[active], r[active]
    _, _, affine_rank = _affine_basis(xa, rank_rtol)
    if np.all(h == 0):
        w = r.copy()
        log_z = 0.0
        log_wa = np.log(ra)
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            score = xa @ h
        if not np.all(np.isfinite(score)):
            raise ValueError("nonfinite field-state products; rescale fixed coordinates")
        logits = np.log(ra) + score
        maximum = float(np.max(logits))
        shifted = logits - maximum
        shifted_z = float(logsumexp(shifted))
        log_wa = shifted - shifted_z
        w = np.zeros_like(r)
        w[active] = np.exp(log_wa)
        log_z = maximum + shifted_z
    # Compute moments relative to a reference point for exact constant-support
    # behavior and reduced cancellation when an arbitrary offset is large.
    offsets = xa - xa[0]
    mean_offset = w[active] @ offsets
    mean = xa[0] + mean_offset
    centered = offsets - mean_offset
    with np.errstate(over="ignore", invalid="ignore"):
        cov = (centered * w[active, None]).T @ centered
    cov = (cov + cov.T) * 0.5
    if not np.all(np.isfinite(cov)) or not np.all(np.isfinite(mean)):
        raise ValueError("nonfinite moments; rescale fixed coordinates")
    eig, rank, condition = _covariance_summary(cov, rank_rtol)
    ess = float(1.0 / (w @ w))
    reference_ess = float(1.0 / (r @ r))
    log_second_ratio = float(logsumexp(2.0 * log_wa - np.log(ra)))
    importance_fraction = float(np.exp(-max(0.0, log_second_ratio)))
    return TiltResult(
        weights=w, mean=mean, covariance=cov, log_partition=float(log_z),
        effective_sample_size=ess,
        reference_effective_sample_size=reference_ess,
        ess_fraction_of_support=ess / int(np.sum(active)),
        importance_ess_fraction=importance_fraction,
        maximum_weight=float(np.max(w)), support_count=int(np.sum(active)),
        affine_rank=affine_rank, covariance_rank=rank,
        covariance_condition_number=condition, covariance_eigenvalues=eig,
        field_identifiable=affine_rank == x.shape[1],
    )


def check_target_convex_hull(
    states: np.ndarray,
    target_mean: np.ndarray,
    base_weights: np.ndarray | None = None,
    *,
    max_points: int = 512,
    tolerance: float = 1e-8,
    rank_rtol: float = 1e-10,
) -> HullResult:
    """Certify hull membership and relative interior on ALL positive-base points.

    The LP maximizes t subject to w_i >= t*r_i, sum(w)=1, and X.T@w=target.
    Positive t is a numerical relative-interior certificate; t near zero is
    reported as boundary or near-boundary. When the cap is exceeded no random
    subset is substituted: membership is explicitly unverified.
    """
    if max_points < 1 or tolerance <= 0 or rank_rtol <= 0 or not np.isfinite(tolerance + rank_rtol):
        raise ValueError("max_points and tolerances must be positive")
    x, r, active = _states_and_weights(states, base_weights)
    target = _field(target_mean, x.shape[1])
    xa, ra = x[active], r[active]
    center, basis, rank = _affine_basis(xa, rank_rtol)
    target_centered = target - center
    residual = target_centered - basis @ (basis.T @ target_centered)
    residual_norm = float(np.linalg.norm(residual))
    scale = max(1.0, float(np.max(np.abs(xa - center))), float(np.max(np.abs(target_centered))))
    common = dict(affine_rank=rank, dimension=x.shape[1],
                  support_count=len(xa), affine_residual=residual_norm)
    if residual_norm > tolerance * scale:
        return HullResult(status="outside_affine_hull", relative_interior_margin=None,
                          solver_message="target mean has a component outside the reference affine span", **common)
    if rank == 0:
        return HullResult(status="relative_interior", relative_interior_margin=1.0,
                          solver_message="singleton affine support; field is not identifiable", **common)
    if len(xa) > max_points:
        return HullResult(status="unverified_point_budget", relative_interior_margin=None,
                          solver_message="full-support LP skipped; no subset was used", **common)
    coord = (xa - center) @ basis
    target_coord = target_centered @ basis
    component_scale = np.max(np.abs(coord), axis=0)
    coord = coord / component_scale
    target_coord = target_coord / component_scale
    aeq = np.vstack([np.ones(len(xa)), coord.T])
    aeq = np.column_stack([aeq, np.zeros(rank + 1)])
    beq = np.r_[1.0, target_coord]
    # -w_i + r_i*t <= 0.
    aub = hstack([-eye(len(xa), format="csc"), ra[:, None]], format="csc")
    objective = np.r_[np.zeros(len(xa)), -1.0]
    result = linprog(
        objective, A_ub=aub, b_ub=np.zeros(len(xa)), A_eq=aeq, b_eq=beq,
        bounds=[(0.0, None)] * len(xa) + [(0.0, 1.0)], method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if result.status == 2:
        return HullResult(status="outside_convex_hull", relative_interior_margin=None,
                          solver_message=str(result.message), **common)
    if not result.success:
        return HullResult(status="unverified_solver_failure", relative_interior_margin=None,
                          solver_message=str(result.message), **common)
    eq_error = float(np.max(np.abs(aeq @ result.x - beq)))
    if eq_error > tolerance:
        return HullResult(status="unverified_solver_feasibility", relative_interior_margin=None,
                          solver_message="returned LP solution failed an explicit equality-residual check", **common)
    # Do not accept a positive solver t if tiny base weights let its feasibility
    # tolerance hide zero reconstructed weights at a boundary point.
    margin = float(min(result.x[-1], np.min(result.x[:-1] / ra)))
    status = "relative_interior" if margin > tolerance else "boundary_or_near_boundary"
    return HullResult(status=status, relative_interior_margin=margin,
                      solver_message=str(result.message), **common)


def fit_training_field(
    states: np.ndarray,
    target_mean: np.ndarray,
    base_weights: np.ndarray | None = None,
    *,
    data_role: str = "train",
    ridge: float = 0.0,
    max_iter: int = 500,
    tolerance: float = 1e-9,
    hull_max_points: int = 512,
    hull_tolerance: float = 1e-8,
    rank_rtol: float = 1e-10,
    condition_limit: float = 1e10,
) -> FieldFitResult:
    """Fit TRAIN target moments by minimizing logZ(h)-h@target+ridge*||h||²/2.

    A role label cannot verify provenance; callers must audit train/test splits.
    Unsupported, boundary, and uncertified target means are blocked even with
    ridge: regularization cannot make such a target exactly attainable. A
    rank-deficient support is optimized only in its identifiable affine span;
    its returned minimum-norm field is explicitly marked nonidentifiable in
    the original coordinates. This is a training diagnostic, not inference.
    """
    if data_role != "train":
        raise ValueError("target-conditioned field fitting is permitted only for declared TRAIN data")
    if not np.isfinite(ridge) or ridge < 0 or max_iter < 1 or tolerance <= 0 or not np.isfinite(tolerance):
        raise ValueError("ridge must be nonnegative; max_iter and tolerance must be positive")
    if condition_limit <= 1 or not np.isfinite(condition_limit):
        raise ValueError("condition_limit must be finite and greater than one")
    x, r, active = _states_and_weights(states, base_weights)
    target = _field(target_mean, x.shape[1])
    hull = check_target_convex_hull(x, target, r, max_points=hull_max_points,
                                  tolerance=hull_tolerance, rank_rtol=rank_rtol)
    limitations = [
        "uses_training_target_mean; not_a_test_time_predictor",
        "finite_reference_support; no_new_cell_states",
        "statistical_field_identifiability_is_not_causal_identifiability",
    ]
    if hull.status != "relative_interior":
        if hull.status.startswith("outside"):
            status = "blocked_outside_support"
        elif hull.status == "boundary_or_near_boundary":
            status = "blocked_boundary_or_near_boundary"
        else:
            status = "blocked_unverified_support"
        limitations.append("a_finite_exact_moment_fit_was_not_certified")
        return FieldFitResult(None, None, status, False, False, False, False,
                              False, None, None, 0, None, ridge, hull, tuple(limitations))
    xa, ra = x[active], r[active]
    _, basis, rank = _affine_basis(xa, rank_rtol)
    identifiable = rank == x.shape[1]
    if not identifiable:
        limitations.append("original_field_has_unidentified_null_directions; minimum_norm_representative_only")
    if ridge > 0:
        limitations.append("ridge_changes_the_moment_equations; optimization_uniqueness_is_not_data_identifiability")
    if rank == 0:
        h = np.zeros(x.shape[1])
        tilted = finite_support_tilt(x, h, r, rank_rtol=rank_rtol)
        error = float(np.linalg.norm(tilted.mean - target))
        return FieldFitResult(h, tilted, "converged_nonidentifiable_constant_support",
                              True, True, False, False, error <= hull_tolerance,
                              0.0, error, 0, 0.0, ridge, hull, tuple(limitations))
    # Center at target so objective avoids subtracting two large similar terms.
    design = (xa - target) @ basis
    log_r = np.log(ra)

    def objective_gradient(eta):
        logits = log_r + design @ eta
        maximum = float(np.max(logits))
        shifted = logits - maximum
        log_z_shift = float(logsumexp(shifted))
        w = np.exp(shifted - log_z_shift)
        value = maximum + log_z_shift + 0.5 * ridge * float(eta @ eta)
        gradient = design.T @ w + ridge * eta
        return value, gradient

    result = minimize(objective_gradient, np.zeros(rank), jac=True, method="L-BFGS-B",
                      options={"maxiter": max_iter, "gtol": tolerance,
                               "ftol": np.finfo(float).eps, "maxls": 50})
    h = basis @ result.x
    tilted = finite_support_tilt(x, h, r, rank_rtol=rank_rtol)
    objective, gradient = objective_gradient(result.x)
    grad_norm = float(np.max(np.abs(gradient)))
    error = float(np.linalg.norm(tilted.mean - target))
    converged = bool(result.success and grad_norm <= max(10 * tolerance, 1e-7))
    reduced_cov = basis.T @ tilted.covariance @ basis
    _, reduced_rank, reduced_condition = _covariance_summary(reduced_cov, rank_rtol)
    well_conditioned = bool(reduced_rank == rank and reduced_condition <= condition_limit)
    if not converged:
        status = "nonconverged"
        limitations.append("optimizer_or_stationarity_check_failed")
    elif not well_conditioned:
        status = "converged_ill_conditioned"
        limitations.append("field_is_numerically_weakly_identified")
    elif not identifiable:
        status = "converged_reduced_rank"
    else:
        status = "converged_regularized" if ridge > 0 else "converged"
    return FieldFitResult(h, tilted, status, bool(result.success), converged,
                          identifiable, well_conditioned, error <= max(10 * tolerance, 1e-7),
                          grad_norm, error, int(result.nit), float(objective), ridge,
                          hull, tuple(limitations))


def gaussian_tilt(
    mean: np.ndarray,
    covariance: np.ndarray,
    field: np.ndarray,
    quadratic: np.ndarray | None = None,
) -> GaussianTiltResult:
    """Exact Gaussian tilt exp(h.T@m + m.T@Q@m/2), requiring positive precision.

    The Gaussian has continuous unbounded support; this is a distinct modeling
    assumption, not a repair of finite-support reweighting or a count likelihood.
    No jitter silently repairs a non-positive-definite reference or precision.
    """
    mu = np.asarray(mean, dtype=np.float64)
    if mu.ndim != 1 or mu.size < 1 or not np.all(np.isfinite(mu)):
        raise ValueError("mean must be a finite nonempty vector")
    k = len(mu)
    h = _field(field, k)
    sigma = np.asarray(covariance, dtype=np.float64)
    if sigma.shape != (k, k) or not np.all(np.isfinite(sigma)):
        raise ValueError("covariance must have finite shape (K,K)")
    if not np.allclose(sigma, sigma.T, rtol=1e-10, atol=1e-12):
        raise ValueError("covariance must be symmetric")
    sigma = (sigma + sigma.T) * 0.5
    try:
        chol_sigma = cho_factor(sigma, lower=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("reference covariance must be positive definite") from exc
    precision = cho_solve(chol_sigma, np.eye(k))
    q = np.zeros((k, k)) if quadratic is None else np.asarray(quadratic, dtype=np.float64)
    if q.shape != (k, k) or not np.all(np.isfinite(q)):
        raise ValueError("quadratic must have finite shape (K,K)")
    if not np.allclose(q, q.T, rtol=1e-10, atol=1e-12):
        raise ValueError("quadratic must be symmetric")
    q = (q + q.T) * 0.5
    new_precision = precision - q
    try:
        chol_new_precision = cho_factor(new_precision, lower=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("tilt is not normalizable: reference_precision - quadratic is not positive definite") from exc
    eig = np.linalg.eigvalsh(new_precision)
    if np.all(q == 0):
        new_cov = sigma.copy()
        new_mu = mu.copy() if np.all(h == 0) else mu + sigma @ h
        log_z = float(h @ mu + 0.5 * h @ sigma @ h)
    else:
        new_cov = cho_solve(chol_new_precision, np.eye(k))
        eta = precision @ mu + h
        new_mu = cho_solve(chol_new_precision, eta)
        logdet_sigma = float(2 * np.sum(np.log(np.diag(chol_sigma[0]))))
        logdet_precision_new = float(2 * np.sum(np.log(np.diag(chol_new_precision[0]))))
        log_z = float(-0.5 * (logdet_sigma + logdet_precision_new)
                      + 0.5 * (eta @ new_mu - mu @ precision @ mu))
    if not np.isfinite(log_z) or not np.all(np.isfinite(new_mu)) or not np.all(np.isfinite(new_cov)):
        raise ValueError("tilted Gaussian moments exceeded finite floating-point scale")
    return GaussianTiltResult(new_mu, new_cov, log_z, float(eig[0]), float(eig[-1] / eig[0]))
