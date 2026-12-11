"""Two-step linear readout differences with one shared uncertain transition.

The primitive coefficient array has shape (action features, output, 1+state).
Channel zero multiplies the reference input 1. A supplied affine family is
center + sum_i v[i] * basis[i]. The same v applies at both physical steps
and to both candidate schedules. Finite bounds refer to ||v|| <= radius.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass
class Quadratic:
    constant: float
    linear: np.ndarray
    matrix: np.ndarray

    def __call__(self, v):
        return float(self.constant + self.linear @ v + v @ self.matrix @ v)


def polynomial(center, basis, initial, schedule, readout):
    center, basis, z, schedule, readout = map(
        lambda a: np.asarray(a, dtype=float), (center, basis, initial, schedule, readout))
    if (center.ndim != 3 or basis.ndim != 4 or basis.shape[1:] != center.shape
            or center.shape[1:] != (len(z), len(z)+1) or readout.shape != z.shape
            or schedule.shape != (2, center.shape[0]-1)):
        raise ValueError("Expected two action rows and compatible coefficient, state and readout axes")
    actions = np.column_stack([np.ones(2), schedule])
    operators = np.einsum("ha,aoi->hoi", actions, center)
    directions = np.einsum("ha,naoi->hnoi", actions, basis)
    initial1 = np.r_[1., z]
    first = operators[0] @ initial1
    first_jac = directions[0] @ initial1
    second = readout @ operators[1]
    second_jac = readout @ directions[1]
    mixed = second_jac[:, 1:] @ first_jac.T
    return Quadratic(float(second @ np.r_[1., first]), first_jac @ second[1:] + second_jac @ np.r_[1., first],
                     (mixed + mixed.T) / 2)


def difference(left, right):
    return Quadratic(left.constant-right.constant, left.linear-right.linear, left.matrix-right.matrix)


def minimum(q, radius):
    """Global trust-region minimum and an attaining parameter, in floating point.

    This numerical optimizer produces feasible witnesses. The exact sign tests
    below verify a bound independently when a ranking certificate is required.
    """
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Finite nonnegative radius required")
    n = len(q.linear)
    if n == 0 or radius == 0:
        return q.constant, np.zeros(n)
    eig, vec = np.linalg.eigh(q.matrix)
    g = vec.T @ q.linear / 2
    lower = max(0., -eig[0])
    shifted = eig + lower
    pole = shifted == 0
    v = np.zeros(n)
    v[~pole] = -g[~pole] / shifted[~pole]
    inactive_at_pole = not np.any(g[pole])
    if inactive_at_pole and np.linalg.norm(v) <= radius:
        if lower > 0:
            v[np.flatnonzero(pole)[0]] = np.sqrt(max(0., radius**2 - v @ v))
    else:
        # Solve for the distance to the pole, preserving precision near it.
        def secular(delta):
            if delta == 0:
                return np.linalg.norm(v)-radius if inactive_at_pole else np.inf
            return np.linalg.norm(g / (shifted+delta)) - radius
        hi = max(2*np.linalg.norm(g)/radius, np.finfo(float).tiny)
        delta = brentq(secular, 0., hi, xtol=np.finfo(float).tiny, rtol=4*np.finfo(float).eps)
        v = -g / (shifted+delta)
    witness = vec @ v
    return q(witness), witness


def interval(q, radius):
    lo, x = minimum(q, radius)
    neg = Quadratic(-q.constant, -q.linear, -q.matrix)
    hi, y = minimum(neg, radius)
    return (lo, -hi), (x, y)


def exact_unrestricted(expression, parameters):
    """Sharp endpoints for an exact rational quadratic on the entire affine family."""
    import sympy as sp
    expression = sp.expand(expression)
    if not parameters:
        return expression, expression
    if expression.free_symbols - set(parameters) or not expression.is_polynomial(*parameters):
        raise ValueError("Expected a polynomial only in the supplied parameters")
    if sp.Poly(expression, *parameters).total_degree() > 2 or not all(
            c.is_Rational for c in sp.Poly(expression, *parameters).coeffs()):
        raise ValueError("Use exact coefficients and a polynomial of degree at most two")
    origin = dict.fromkeys(parameters, 0)
    h = sp.hessian(expression, parameters)
    slope = sp.Matrix([sp.diff(expression, p).subs(origin) for p in parameters])
    candidates = sp.linsolve((h, -slope), parameters)
    if candidates == sp.EmptySet:
        return -sp.oo, sp.oo
    station = dict(zip(parameters, next(iter(candidates))))
    value = sp.simplify(expression.subs(station, simultaneous=True))
    return (value if h.is_positive_semidefinite else -sp.oo,
            value if h.is_negative_semidefinite else sp.oo)


def verify_ball_lower(q, radius, margin, multiplier):
    """Prove q(v)>=margin on ||v||<=radius using a supplied multiplier.

    Uses exact rational arithmetic on the given coefficients (including exact
    binary values if floats are supplied). A false result is inconclusive.
    """
    import sympy as sp
    r, m, lam = map(sp.Rational, (radius, margin, multiplier))
    if r < 0 or lam < 0:
        raise ValueError("Radius and multiplier must be nonnegative")
    n = len(q.linear)
    gram = sp.zeros(n+1)
    for i in range(n):
        for j in range(n):
            gram[i,j] = (sp.Rational(q.matrix[i,j]) + sp.Rational(q.matrix[j,i]))/2
        gram[i,i] += lam
        gram[i,n] = gram[n,i] = sp.Rational(q.linear[i])/2
    gram[n,n] = sp.Rational(q.constant) - m - lam*r*r
    return gram.is_positive_semidefinite is True
