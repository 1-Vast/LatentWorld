"""Approximate a population expectation with a positive subset of its observed states."""
import numpy as np
from scipy.optimize import linprog


def support_points(features, budget):
    features = np.asarray(features, dtype=np.float64)
    n = len(features)
    if budget < 1 or not n or not np.isfinite(features).all():
        raise ValueError("nonempty finite cell features and a positive budget required")
    if n <= budget:
        return np.arange(n), np.full(n,1/n)
    centered = features-features.mean(axis=0)
    u, singular, _ = np.linalg.svd(centered, full_matrices=False)
    rank = min(budget-1, int((singular > max(1e-12, singular[0]*1e-9)).sum()))
    constraints = np.vstack([np.ones(n),u[:,:rank].T])
    target = constraints.mean(axis=1)
    result = linprog(np.zeros(n), A_eq=constraints, b_eq=target, bounds=(0,None), method="highs-ds")
    if not result.success:
        raise RuntimeError(result.message)
    chosen=np.flatnonzero(result.x>1e-12)
    mass=result.x[chosen]
    if len(mass)>budget or np.max(np.abs(constraints[:,chosen]@mass-target))>1e-7:
        raise RuntimeError("positive support missed the requested moment tolerance")
    return chosen, mass/mass.sum()


def readout(reference_mean, selected_reference, treated, mass):
    """Use these same cells and weights for each action; returned vectors are RNA means."""
    return reference_mean + np.tensordot(mass, treated-selected_reference, axes=(0,0))
