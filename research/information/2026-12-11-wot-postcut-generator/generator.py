"""Positive post-cut generators, with age-conditioned capacity controls."""

import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.optimize import minimize


SIZE = 6
ROW, COL = np.where(~np.eye(SIZE, dtype=bool))
PHASE_END = 2.0


def generator(rates):
    result = np.zeros((SIZE, SIZE))
    result[ROW, COL] = rates
    result[np.diag_indices(SIZE)] = -result.sum(axis=1)
    return result


def rate_gradient(matrix):
    return matrix[ROW, COL] - matrix[ROW, ROW]


def pieces(left, right):
    spans = ((left, min(right, PHASE_END), 0), (max(left, PHASE_END), right, 1))
    return [(a, b, phase) for a, b, phase in spans if b > a]


def kernel(pair, left, right):
    result = np.eye(SIZE)
    assert right >= left >= 0
    for a, b, phase in pieces(left, right):
        result = result @ expm((b - a) * pair[phase])
    return result


def modes(arm, base):
    if arm == "stationary":
        return ("fit", "fit"), np.full(len(ROW), 0.06), np.zeros(len(ROW))
    if arm == "speed":
        return ("scale", "base"), np.ones(1), np.ones(1)
    mapping = {"always": ("fit", "fit"), "early": ("fit", "base"), "late": ("base", "fit")}
    rates = base[ROW, COL]
    return mapping[arm], rates, rates


def integrate_loss(phase_mode, base, reference, edges):
    split = [(initial, observed, pieces(a, b)) for initial, a, b, observed in edges]
    factor = 1 / len(edges)

    def objective(parameters):
        if phase_mode[0] == "scale":
            dynamic = {"scale": parameters[0] * base, "base": base}
        else:
            dynamic = {"fit": generator(parameters), "base": base}
        transforms = {}
        accum = {}
        penalty = 0.006 if phase_mode[0] == "scale" else 0.002
        displacement = parameters - reference
        loss = penalty * np.dot(displacement, displacement)
        gradient = 2 * penalty * displacement
        for initial, observed, spans in split:
            intervals = [(b - a, phase_mode[k]) for a, b, k in spans]
            prefixes = [initial]
            for interval in intervals:
                dt, name = interval
                if interval not in transforms:
                    transforms[interval] = expm(dt * dynamic[name])
                prefixes.append(prefixes[-1] @ transforms[interval])
            residual = prefixes[-1] - observed
            loss += factor * (residual @ residual)
            co_vector = 2 * factor * residual
            for i in range(len(intervals) - 1, -1, -1):
                interval = intervals[i]
                if interval[1] != "base":
                    contribution = np.outer(prefixes[i], co_vector)
                    accum[interval] = accum.get(interval, 0) + contribution
                co_vector = transforms[interval] @ co_vector
        for (dt, name), deriv in accum.items():
            back = dt * expm_frechet((dt * dynamic[name]).T, deriv, compute_expm=False)
            gradient += rate_gradient(back) if name == "fit" else np.array([np.sum(back * base)])
        return loss, gradient

    return objective


def velocity_loss(phase_mode, base, reference, edges):
    # A linear bridge of population probabilities has constant derivative.
    # Simpson quadrature is exact for the squared loss within each phase.
    points = []
    for initial, left, right, observed in edges:
        dt = right - left
        direction = observed - initial
        for a, b, phase in pieces(left, right):
            for t, weight in zip((a, (a + b) / 2, b), (1 / 6, 2 / 3, 1 / 6)):
                x = initial + (t - left) / dt * direction
                points.append((phase_mode[phase], x, direction, dt, weight * (b - a) / dt / len(edges)))

    def objective(parameters):
        dynamic = {"fit": generator(parameters), "base": base}
        shift = parameters - reference
        loss = 0.002 * np.dot(shift, shift)
        grad = 0.004 * shift
        for name, x, direction, dt, weight in points:
            residual = dt * (x @ dynamic[name]) - direction
            loss += weight * np.dot(residual, residual)
            if name == "fit":
                grad += 2 * dt * weight * rate_gradient(np.outer(x, residual))
        return loss, grad

    return objective


def fit(edges, arm, frozen=None, scheme="endpoint"):
    base = np.zeros((SIZE, SIZE)) if frozen is None else frozen
    phase_mode, initial, reference = modes(arm, base)
    loss = integrate_loss if scheme == "endpoint" else velocity_loss
    objective = loss(phase_mode, base, reference, edges)
    result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                      bounds=[(0.0, None)] * len(initial),
                      options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 700})
    assert result.success, result.message
    active = result.x[0] * base if arm == "speed" else generator(result.x)
    pair = np.stack([base if name == "base" else active for name in phase_mode])
    assert np.min(pair[:, ROW, COL]) >= 0 and np.max(np.abs(pair.sum(axis=2))) < 1e-10
    return pair
