from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from .state import PopulationState, finite_array


@dataclass(frozen=True)
class ObservedSpatialGraph:
    adjacency: object
    cell_ids: tuple[str, ...]
    section_ids: tuple[str, ...]
    coordinate_unit: str
    provenance: str

    def __post_init__(self):
        w = sparse.csr_matrix(self.adjacency, dtype=float).copy()
        n = len(self.cell_ids)
        if n == 0 or w.shape != (n, n) or len(self.section_ids) != n:
            raise ValueError("Graph, cell and physical-section identities must align")
        if len(set(self.cell_ids)) != n or any(not v for v in self.section_ids):
            raise ValueError("Unique cells and real physical-section IDs are required")
        if not self.coordinate_unit or not self.provenance:
            raise ValueError("Observed coordinate units and provenance are required")
        if not np.isfinite(w.data).all() or (w.data < 0).any() or np.any(w.diagonal() != 0):
            raise ValueError("Graph weights must be finite, nonnegative and without self loops")
        w.eliminate_zeros()
        i, j = w.nonzero()
        sections = np.asarray(self.section_ids)
        if np.any(sections[i] != sections[j]):
            raise ValueError("Edges crossing physical sections are invalid")
        row_sum = np.asarray(w.sum(1)).ravel()
        inv = np.divide(1.0, row_sum, out=np.zeros_like(row_sum), where=row_sum > 0)
        w = sparse.diags(inv) @ w
        object.__setattr__(self, "adjacency", w.tocsr())
        object.__setattr__(self, "cell_ids", tuple(self.cell_ids))
        object.__setattr__(self, "section_ids", tuple(self.section_ids))

    @classmethod
    def from_coordinates(cls, coords, cell_ids, section_ids, *, k: int,
                         coordinate_unit: str, provenance: str):
        coords = finite_array(coords, ndim=2, name="observed coordinates")
        if len(coords) != len(cell_ids) or len(section_ids) != len(coords):
            raise ValueError("Coordinate metadata not aligned")
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be positive")
        rows, cols = [], []
        sections = np.asarray(section_ids)
        for section in sorted(set(section_ids)):
            ids = np.flatnonzero(sections == section)
            if len(ids) < 2:
                continue
            tree = cKDTree(coords[ids])
            _, neighbors = tree.query(coords[ids], k=min(k + 1, len(ids)))
            for local, candidates in enumerate(np.atleast_2d(neighbors)):
                candidates = [int(j) for j in candidates if int(j) != local][:k]
                rows.extend([int(ids[local])] * len(candidates))
                cols.extend(int(ids[j]) for j in candidates)
        w = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(coords), len(coords)))
        return cls(w, tuple(cell_ids), tuple(section_ids), coordinate_unit, provenance)


def edge_cross_covariance(state: PopulationState, graph: ObservedSpatialGraph, *, cell_ids,
                          symmetrize: bool = True):
    """Observed within-section E[(m_i-mu_s)(Wm_i-mu_s)^T].

    This cross-moment need not be positive semidefinite; it is NOT a covariance
    susceptibility by thermodynamic identity. Use it as a separate hypothesis.
    No graph is inferred from an OT coupling or an expression-space neighbor.
    """
    if tuple(cell_ids) != graph.cell_ids or len(state.values) != len(graph.cell_ids):
        raise ValueError("Graph ordering does not match source population cells")
    x, weights = state.values, state.weights
    sections = np.asarray(graph.section_ids)
    centered = np.zeros_like(x)
    for section in sorted(set(graph.section_ids)):
        ids = np.flatnonzero(sections == section)
        local_w = weights[ids]
        if local_w.sum() == 0:
            continue
        mu = local_w @ x[ids] / local_w.sum()
        centered[ids] = x[ids] - mu
    valid = np.asarray(graph.adjacency.sum(1)).ravel() > 0
    total = weights[valid].sum()
    if total <= 0:
        raise ValueError("No weighted observed edges")
    cross = centered.T @ ((weights * valid / total)[:, None] * (graph.adjacency @ centered))
    return (cross + cross.T) / 2 if symmetrize else cross
