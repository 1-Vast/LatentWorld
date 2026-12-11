from __future__ import annotations
import numpy as np
from .state import finite_array


def _rank_info(x, rtol):
    s = np.linalg.svd(x, compute_uv=False)
    cutoff = float(s[0] * rtol) if len(s) and s[0] > 0 else 0.0
    rank = int(np.sum(s > cutoff))
    p = x.shape[1]
    condition = float(s[0] / s[p - 1]) if p > 0 and rank == p else None
    return {"rank": rank, "n_columns": p, "n_rows": x.shape[0],
            "singular_values": s.tolist(), "rank_tolerance": cutoff,
            "condition_number_full_columns": condition, "full_column_rank": rank == p}


def residual_rank_certificate(mechanism_design, nuisance_design=None, *, rtol=1e-8):
    """Data rank of (I - B B^+) Phi, before any ridge regularizer.

    Rows must represent response observations with a declared biological unit.
    Repeated cells/seeds do not manufacture independent experimental variation.
    Full rank establishes uniqueness only in THIS fixed linear feature family.
    It says nothing by itself about unobserved confounding or causal truth.
    """
    x = finite_array(mechanism_design, ndim=2, name="mechanism design")
    if not 0 < rtol < 1:
        raise ValueError("rtol must be in (0,1)")
    nuisance_rank = 0
    residual = x
    if nuisance_design is not None:
        b = finite_array(nuisance_design, ndim=2, name="nuisance design")
        if len(b) != len(x):
            raise ValueError("Design rows are not aligned")
        if b.size:
            # Equilibrate nuisance columns so equivalent units preserve the projection.
            scales = np.max(np.abs(b), axis=0)
            active = scales > 0
            normalized = b[:, active] / scales[active]
            left, singular, _ = np.linalg.svd(normalized, full_matrices=False)
            retained = singular > (singular[0] * rtol if singular.size else 0)
            basis = left[:, retained]
            nuisance_rank = basis.shape[1]
            residual = x - basis @ (basis.T @ x)
    raw = _rank_info(x, rtol)
    # Residual roundoff can falsely look full-rank if scaled by its own tiny norm.
    raw_scale = max(float(np.linalg.norm(x, 2)), np.finfo(float).tiny)
    s = np.linalg.svd(residual, compute_uv=False)
    cutoff = rtol * raw_scale
    rank = int(np.sum(s > cutoff))
    p = x.shape[1]
    nonzero = s[s > cutoff]
    return {"raw": raw, "nuisance_rank": nuisance_rank,
            "residual_rank": rank, "mechanism_parameters": p,
            "full_column_rank_after_nuisance": rank == p,
            "residual_singular_values": s.tolist(), "absolute_cutoff": cutoff,
            "residual_condition_number": float(nonzero[0] / nonzero[-1]) if rank == p else None,
            "status": "full_rank_in_declared_linear_model" if rank == p else "rank_deficient",
            "ridge_restores_identifiability": False,
            "causal_identification": "not_established"}


def estimability_error(training_design, proposed_rows, *, rtol=1e-8):
    """Distance to the training design row space (0 = an estimable linear contrast).

    A small value is necessary for linear parameter ambiguity not to affect a
    prediction. It is not an OOD detector or a biological extrapolation guarantee.
    """
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must be in (0,1)")
    x = finite_array(training_design, ndim=2)
    v = finite_array(proposed_rows, ndim=2)
    if x.shape[1] != v.shape[1]:
        raise ValueError("Feature dimensions differ")
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    keep = s > (s[0] * rtol if s.size else 0)
    basis = vt[keep]
    projected = (v @ basis.T) @ basis
    # Normalize rows before projection so tiny nonzero OOD actions are not
    # mistaken for estimable contrasts through an arbitrary denominator floor.
    scale = np.max(np.abs(v), axis=1)
    unit_rows = np.divide(v, scale[:, None], out=np.zeros_like(v), where=scale[:, None] > 0)
    projected_unit = (unit_rows @ basis.T) @ basis
    denominator = np.linalg.norm(unit_rows, axis=1)
    return np.divide(np.linalg.norm(unit_rows - projected_unit, axis=1), denominator,
                     out=np.zeros(len(v)), where=denominator > 0)
