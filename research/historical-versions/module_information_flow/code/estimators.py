"""Evaluation operators for independent batches and partially observed vectors."""

import numpy as np


def _distance(left, right):
    return np.linalg.norm(left[..., :, None, :] - right[..., None, :, :], axis=-1).mean(axis=(-1, -2))


def marginal_energy(first, second, target):
    """Estimate energy for single-point marginals, with the repo's dimension scaling.

    Arrays are [n, d] or [..., n, d]. Each prediction batch must be an
    independent draw of the same size conditional on the same fixed input and model. Points
    within a prediction batch may be dependent. Each target batch must consist
    of independent target points and be independent of the predictions.
    """
    first, second, target = (np.asarray(x, dtype=np.float64) for x in (first, second, target))
    if any(x.ndim < 2 or not np.isfinite(x).all() for x in (first, second, target)):
        raise ValueError("expected finite arrays with a sample and a feature axis")
    if not first.shape[:-2] == second.shape[:-2] == target.shape[:-2]:
        raise ValueError("batch axes must match")
    if first.shape[-2] != second.shape[-2]:
        raise ValueError("prediction batches must have the same sample size")
    dimension = first.shape[-1]
    if dimension < 1 or any(x.shape[-1] != dimension or x.shape[-2] == 0 for x in (first, second, target)):
        raise ValueError("expected nonempty point sets in the same feature space")
    n_target = target.shape[-2]
    if n_target < 2:
        raise ValueError("target requires at least two independent points")
    target_internal = _distance(target, target) * n_target / (n_target - 1)
    return (_distance(first, target) + _distance(second, target)
            - _distance(first, second) - target_internal) / np.sqrt(dimension)


def v_energy(first, target):
    """Reproduce finite empirical Energy on possibly batched arrays."""
    return (2 * _distance(first, target) - _distance(first, first)
            - _distance(target, target)) / np.sqrt(first.shape[-1])


def estimable_contrasts(loadings, panel_masks):
    """Return nontrivial orthonormal contrasts for the full-coordinate loading matrix.

    To represent ProgramProjector's full-panel statistic, divide each input
    column by its original absolute weight sum before calling this function.
    """
    loadings = np.asarray(loadings, dtype=np.float64)
    panel_masks = np.asarray(panel_masks)
    if (loadings.ndim != 2 or min(loadings.shape) == 0 or not np.isfinite(loadings).all()
            or panel_masks.ndim != 2 or panel_masks.dtype != bool or len(panel_masks) == 0
            or panel_masks.shape[1] != len(loadings)):
        raise ValueError("expected finite [features, coordinates] loadings and boolean [panels, features] masks")
    common = panel_masks.all(axis=0)
    missing_loadings = loadings[~common]
    _, singular_values, right = np.linalg.svd(missing_loadings, full_matrices=True)
    loading_scale = np.linalg.norm(loadings, ord=2)
    tolerance = loading_scale * max(loadings.shape) * np.finfo(float).eps
    rank = int((singular_values > tolerance).sum())
    contrasts = right[rank:].T
    if contrasts.shape[1]:
        _, remaining, right = np.linalg.svd(loadings @ contrasts, full_matrices=False)
        contrasts = contrasts @ right[remaining > tolerance].T
    observable_weights = loadings @ contrasts
    observable_weights[~common] = 0
    return contrasts, observable_weights, common
