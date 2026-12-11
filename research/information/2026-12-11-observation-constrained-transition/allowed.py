"""Compress one saved state against a set of observation-compatible future readers."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from replay import squared_weights


@dataclass
class Reader:
    states: int
    design: np.ndarray | None = None
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    fixed: np.ndarray | None = None

    def extreme(self, d):
        """Return the reader attaining the largest d @ reader."""
        if self.fixed is not None:
            return self.fixed
        if self.design is None:
            return (d > 0).astype(float)
        a = np.vstack((self.design, -self.design))
        b = np.r_[self.upper, -self.lower]
        sol = linprog(-d, A_ub=a, b_ub=b, bounds=(0, 1), method="highs")
        if not sol.success:
            raise RuntimeError(sol.message)
        assert np.all(a @ sol.x <= b + 1e-7)
        return sol.x


def reader_set(design, outcomes, nominal, scale):
    """Use source discrepancies to specify a tolerance; include the source-trained anchor."""
    observed = design @ nominal
    radius = np.maximum(scale, np.max(abs(observed - outcomes), axis=0))
    return [Reader(len(nominal), design, np.maximum(0, y - r), np.minimum(1, y + r))
            for y, r in zip(outcomes.T, radius)], radius


def worst_readers(d, queries):
    """Produce the active reader for each sign of each level/contrast."""
    return np.stack([sum(coef * reader.extreme(sign * coef * d) for coef, reader in terms)
                     for terms in queries for sign in (-1, 1)])


def compress(p, ids, nominal, queries=None):
    if queries is None:
        weights, _ = squared_weights(nominal[ids], p @ nominal)
        return np.bincount(ids, weights=weights, minlength=len(p)), 0

    # Each feasible reader contributes both signed error inequalities.
    cuts = np.concatenate([nominal.T, -nominal.T])
    for iteration in range(180):
        coefficients = cuts[:, ids]
        result = linprog(np.r_[np.zeros(len(ids)), 1],
                         A_ub=np.column_stack((coefficients, -np.ones(len(cuts)))),
                         b_ub=cuts @ p,
                         A_eq=[np.r_[np.ones(len(ids)), 0]], b_eq=[1], bounds=(0, None),
                         method="highs")
        if not result.success:
            raise RuntimeError(result.message)
        sparse = np.bincount(ids, weights=result.x[:-1], minlength=len(p))
        d = sparse - p
        witnesses = worst_readers(d, queries)
        # The error at each witness is signed by testing both orientations.
        active = witnesses.reshape(-1, 2, len(p))
        signed = (active * np.array([-1, 1])[None, :, None]).reshape(-1, len(p))
        errors = signed @ d
        if max(errors) <= result.fun + 2e-7:
            return sparse, iteration + 1
        cuts = np.vstack([cuts, signed[errors > result.fun + 1e-7]])
    raise RuntimeError("Robust master LP did not reach its separation tolerance.")


def objective(d, queries):
    witnesses = worst_readers(d, queries)
    return float(np.max((witnesses @ d).reshape(-1, 2) * [-1, 1]))


def menu(current, arms):
    fixed = [[(1, Reader(len(x), fixed=x))] for x in current.T]
    levels = [[(1, reader)] for arm in arms for reader in arm]
    contrasts = [[(-1, a), (1, b)] for a, b in zip(*arms)]
    return fixed + levels + contrasts


def methods(p, budget, current, forward, allowed, permuted=None):
    nominal = np.column_stack([current, *forward, forward[1] - forward[0]])
    available = np.flatnonzero(p > 1e-14)
    goal = p @ nominal
    support = []
    for _ in range(min(budget, len(available))):
        _, selected = min((squared_weights(nominal[support + [i]], goal)[1], i)
                          for i in available if i not in support)
        support.append(selected)
    ids = np.array(support)
    fixed = [[Reader(len(p), fixed=x) for x in f.T] for f in forward]
    prior = [[Reader(len(p)) for _ in f.T] for f in forward]
    tight = menu(current, allowed)
    query_sets = {"mean": None, "nominal": menu(current, fixed),
                  "box": menu(current, prior), "observed": tight}
    if permuted is not None:
        query_sets["permuted"] = menu(current, permuted)
    states = {name: compress(p, ids, nominal, q) for name, q in query_sets.items()}
    states["dense"] = (p, 0)
    for name, (q, _) in states.items():
        assert min(q) >= 0 and np.isclose(q.sum(), 1)
        if name != "dense":
            assert np.count_nonzero(q) <= budget
    reference = {name: objective(q - p, tight) for name, (q, _) in states.items()}
    assert reference["observed"] <= reference["nominal"] + 3e-7
    return states, reference
