"""Stable balanced entropic OT for research diagnostics, not biological lineage.

The coupling minimizes <C,P> + epsilon sum P(log P - 1), with exactly fixed
marginals up to the declared numerical tolerance. It is a cost-dependent
mathematical coupling. It neither discovers an observed spatial graph nor
identifies the actual transition of an individual cell.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


class SinkhornConvergenceError(RuntimeError):
    """Raised rather than silently using a plan that violates its marginals."""


@dataclass(frozen=True)
class TransportResult:
    plan: np.ndarray
    transport_cost: float
    regularized_objective: float
    iterations: int
    max_marginal_error: float
    converged: bool
    epsilon: float
    interpretation: str = "cost_selected_coupling_not_observed_pairing"


def _weights(w, n):
    w = np.ones(n) if w is None else np.asarray(w, dtype=np.float64)
    if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("marginals must be finite nonnegative vectors with positive mass")
    # Each input represents a probability distribution; mass normalization is explicit.
    w = w / w.max()
    return w / w.sum()


def _logsumexp(x, axis):
    m = np.max(x, axis=axis, keepdims=True)
    if not np.isfinite(m).all():
        raise ValueError("a positive-mass marginal has no feasible finite-cost edge")
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def balanced_sinkhorn(cost, *, source_weights=None, target_weights=None,
                      epsilon=0.1, tolerance=1e-9, max_iterations=10000,
                      support_mask=None, check_every=10, return_on_failure=False):
    """Log-domain Sinkhorn; handles unequal counts, zeros and forbidden edges.

    Parameters
    ----------
    cost : (N,M) nonnegative finite values or +inf for forbidden edges.
    source_weights/target_weights : separately normalized to probability mass 1.
    support_mask : optional (N,M) bool; false forbids transport exactly.
    epsilon : regularization in the units of cost, frozen on training/validation.
    tolerance : maximum absolute row/column marginal error (probability mass).

    Even if each row/column has an edge, the support may be globally infeasible.
    Such a problem fails convergence and raises by default. This function does not
    infer births/deaths or compare absolute cell counts: use an explicitly audited
    unbalanced model if those data and assumptions exist.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or min(cost.shape) < 1 or np.isnan(cost).any() or (cost < 0).any():
        raise ValueError("cost must be a nonempty nonnegative (N,M) matrix; NaN/-inf forbidden")
    if not np.isfinite(epsilon) or epsilon <= 0 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("epsilon and tolerance must be positive finite values")
    if not isinstance(max_iterations, int) or max_iterations < 1 or not isinstance(check_every, int) or check_every < 1:
        raise ValueError("iteration budgets must be positive integers")
    if support_mask is not None:
        support_mask = np.asarray(support_mask)
        if support_mask.dtype != np.bool_ or support_mask.shape != cost.shape:
            raise ValueError("support_mask must be boolean with the same shape as cost")
        cost = np.where(support_mask, cost, np.inf)
    a, b = _weights(source_weights, cost.shape[0]), _weights(target_weights, cost.shape[1])
    row, col = np.flatnonzero(a > 0), np.flatnonzero(b > 0)
    c = cost[np.ix_(row, col)]
    aa, bb = a[row], b[col]
    if not np.isfinite(c).any(axis=1).all() or not np.isfinite(c).any(axis=0).all():
        raise ValueError("positive-mass marginals cannot be matched to permitted finite-cost edges")
    log_kernel = -c / epsilon
    log_a, log_b = np.log(aa), np.log(bb)
    log_u, log_v = np.zeros_like(aa), np.zeros_like(bb)
    converged = False
    error = np.inf
    for iteration in range(1, max_iterations + 1):
        log_u = log_a - _logsumexp(log_kernel + log_v[None, :], axis=1)
        log_v = log_b - _logsumexp(log_kernel + log_u[:, None], axis=0)
        # Dual gauge does not change P; prevents unnecessary common-offset drift.
        shift = float(log_u.mean())
        log_u -= shift
        log_v += shift
        if iteration % check_every == 0 or iteration == max_iterations:
            plan_active = np.exp(log_kernel + log_u[:, None] + log_v[None, :])
            error = max(float(np.max(np.abs(plan_active.sum(axis=1)-aa))),
                        float(np.max(np.abs(plan_active.sum(axis=0)-bb))))
            if error <= tolerance:
                converged = True
                break
    if not converged and not return_on_failure:
        raise SinkhornConvergenceError(f"Sinkhorn did not satisfy marginal tolerance: error={error:.6g}, "
                                       f"tolerance={tolerance:.6g}, iterations={iteration}. "
                                       "Check support feasibility and epsilon; do not treat this plan as valid.")
    full_plan = np.zeros_like(cost)
    full_plan[np.ix_(row, col)] = plan_active
    finite = np.isfinite(c)
    transport_cost = float(np.sum(plan_active[finite] * c[finite]))
    positive = plan_active > 0
    entropy_term = float(np.sum(plan_active[positive] * (np.log(plan_active[positive]) - 1)))
    return TransportResult(full_plan, transport_cost, transport_cost+epsilon*entropy_term,
                           iteration, error, converged, float(epsilon))


def barycentric_projection(result: TransportResult, target_features):
    """Cost-dependent barycentric diagnostic, NEVER a ground-truth training label.

    The barycenter generally contracts heterogeneity; do not evaluate it as the
    whole predicted endpoint distribution. Zero-source-mass rows return NaN.
    """
    y = np.asarray(target_features, dtype=np.float64)
    if not result.converged:
        raise ValueError("cannot project an unconverged transport plan")
    if y.ndim != 2 or len(y) != result.plan.shape[1] or not np.isfinite(y).all():
        raise ValueError("target_features must be finite and align with target columns")
    mass = result.plan.sum(axis=1)
    out = np.full((len(mass), y.shape[1]), np.nan)
    positive = mass > 0
    out[positive] = (result.plan[positive] @ y) / mass[positive, None]
    return out
