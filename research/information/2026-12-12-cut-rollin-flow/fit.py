"""Fit bounded Markov generators from real-time snapshot intervals."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.optimize import minimize


@dataclass
class Route:
    start: np.ndarray
    target: np.ndarray
    actions: tuple[int, ...]
    weight: float


def one_step(nodes):
    """Fisher-Rao arcs through square-root distributions, with physical h=1."""
    abscissa, quadrature = np.polynomial.legendre.leggauss(6)
    t = (abscissa+1) / 2
    mass, velocity, weights, action = [], [], [], []
    for row in nodes:
        assert len(row.actions) == 1
        x = np.sqrt(.9999*row.start + .0001/len(row.start))
        y = np.sqrt(.9999*row.target + .0001/len(row.target))
        angle = np.arccos(np.clip(x @ y, -1, 1))
        if angle < 1e-7:
            gamma = (1-t[:, None])*x + t[:, None]*y
            speed = np.broadcast_to(y - x, gamma.shape)
        else:
            gamma = (np.sin((1-t)*angle)[:, None]*x + np.sin(t*angle)[:, None]*y)/np.sin(angle)
            speed = angle*(-np.cos((1-t)*angle)[:, None]*x + np.cos(t*angle)[:, None]*y)/np.sin(angle)
        mass.extend(gamma**2)
        velocity.extend(2*gamma*speed)
        weights.extend(quadrature*row.weight/2)
        action.extend([row.actions[0]]*len(t))
    return tuple(map(np.array, (mass, velocity, weights, action)))


def prepare(routes):
    """Batch equal action strings to propagate each cohort in physical order."""
    result = []
    for actions in sorted({r.actions for r in routes}):
        rows = [r for r in routes if r.actions == actions]
        result.append((actions, np.stack([r.start for r in rows]),
                        np.stack([r.target for r in rows]), np.array([r.weight for r in rows])))
    return result


def fit(n, prefix, observed, predicted, objective, rollin, init=None):
    # Same finite-state topology, penalty, targets and bounds across all four fits.
    bins = np.arange(n)
    bits = (n-1).bit_length()
    origins = np.repeat(bins, bits)
    destinations = origins ^ np.tile(1 << np.arange(bits), n)
    rates_per_action = len(origins)
    anchor = np.full((2, rates_per_action), .10)
    prefix_weight = sum(row.weight for row in prefix)
    tail_weight = sum(row.weight for row in observed)
    assert np.isclose(tail_weight, sum(row.weight for row in predicted))
    arcs = one_step(prefix) if objective == "fm" else None
    routes = [Route(row.start, row.target, row.actions, row.weight*(1-rollin))
              for row in observed]
    if rollin:
        routes.extend(Route(row.start, row.target, row.actions, row.weight*rollin)
                      for row in predicted)
    if arcs is None:
        routes.extend(prefix)
    batches = prepare(routes)
    normalizer = prefix_weight + tail_weight

    def build(rates):
        q = np.zeros((2,n,n))
        q[:, origins, destinations] = rates.reshape(2, -1)
        q[:, bins, bins] = -q.sum(-1)
        return q

    def loss(rates):
        q = build(rates)
        p = np.stack([expm(g) for g in q])
        g_p, g_q = np.zeros_like(p), np.zeros_like(q)
        cost = 0.
        for actions, starts, targets, weights in batches:
            states = [starts]
            for act in actions:
                states.append(states[-1] @ p[act])
            err = states[-1]-targets
            weighted = weights[:,None]*err
            cost += np.sum(err*weighted)
            carry = 2*weighted
            for a, state in zip(reversed(actions), reversed(states[:-1])):
                g_p[a] += state.T @ carry
                carry = carry @ p[a].T
        if arcs is not None:
            mass, velocity, weights, action = arcs
            for a in (0, 1):
                use = action == a
                z, v, w = mass[use], velocity[use], weights[use]
                err = z@q[a]-v
                cost += np.sum((w[:,None]*err)*err)
                g_q[a] += 2*z.T@(w[:,None]*err)
        for a in (0, 1):
            g_q[a] += expm_frechet(q[a].T, g_p[a], compute_expm=False)
        penalty = .005
        shrink = rates.reshape(2,-1)-anchor
        cost = cost/normalizer+penalty*np.sum(shrink**2)
        grad = (g_q[:,origins,destinations]-g_q[:,origins,origins])/normalizer+2*penalty*shrink
        return cost, grad.ravel()

    initial = anchor.ravel() if init is None else init
    result = minimize(loss, initial, method="L-BFGS-B", jac=True,
                      bounds=[(0, 2)]*len(initial), options={"ftol": 1e-12, "maxiter": 750})
    if not result.success:
        raise RuntimeError(result.message)
    q = build(result.x)
    np.testing.assert_allclose(q.sum(-1), 0, atol=1e-12)
    return q, result.x, result.fun
