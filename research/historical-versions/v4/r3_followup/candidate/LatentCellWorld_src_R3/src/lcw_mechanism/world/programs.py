from __future__ import annotations
import hashlib
import numpy as np
from .state import finite_array


class ProgramProjector:
    """Fixed signed gene-program coordinates. No learned or implied biology.

    matrix [G,K]; expression [N,G]; measured/visible [G] or [N,G]. Mask hidden
    genes BEFORE every statistic, including overlapping programs. Values use
    the measured-subset denominator; partial coverage is reported explicitly.
    """
    def __init__(self, gene_ids, program_ids, matrix, *, provenance: str, min_genes: int = 1):
        self.gene_ids, self.program_ids = tuple(gene_ids), tuple(program_ids)
        self.matrix = finite_array(matrix, ndim=2, name="program matrix").copy()
        if self.matrix.shape != (len(self.gene_ids), len(self.program_ids)):
            raise ValueError("Program matrix shape mismatch")
        if len(set(self.gene_ids)) != len(self.gene_ids) or len(set(self.program_ids)) != len(self.program_ids):
            raise ValueError("Coordinate identifiers must be unique")
        if (np.abs(self.matrix).sum(0) == 0).any():
            raise ValueError("Empty programs are not coordinates")
        if not provenance or not isinstance(min_genes, int) or min_genes < 1:
            raise ValueError("Record provenance and a positive minimum measured gene count")
        self.provenance, self.min_genes = provenance, min_genes
        self.matrix.setflags(write=False)

    @property
    def coordinate_id(self):
        h = hashlib.sha256()
        h.update(repr((self.gene_ids, self.program_ids, self.provenance, self.min_genes)).encode())
        h.update(self.matrix.tobytes())
        return "fixed-program:" + h.hexdigest()

    def transform(self, expression, *, gene_ids, measured=None, visible=None):
        x = np.asarray(expression, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != len(self.gene_ids) or tuple(gene_ids) != self.gene_ids:
            raise ValueError("Expression panel/order mismatch")
        mask = np.ones(x.shape, dtype=bool)
        for incoming in (measured, visible):
            if incoming is not None:
                a = np.asarray(incoming)
                if a.dtype != bool or a.shape not in ((x.shape[1],), x.shape):
                    raise ValueError("Masks must be boolean and aligned")
                mask &= a
        if not np.isfinite(x[mask]).all():
            raise ValueError("Observed values must be finite")
        counts = mask.astype(np.int64) @ (self.matrix != 0).astype(np.int64)
        if (counts < self.min_genes).any():
            raise ValueError("Program coverage below minimum; missing programs cannot be zero-filled")
        absolute = np.abs(self.matrix)
        denominator = mask.astype(float) @ absolute
        scores = np.where(mask, x, 0.0) @ self.matrix / denominator
        coverage = denominator / absolute.sum(0)
        common_mask = bool(len(mask) > 0 and np.all(mask == mask[0]))
        # The same program weights evaluated on different measured subsets are
        # different coordinates. Variable cell masks are valid reconstruction
        # inputs but are NOT a single comparable mechanism coordinate system.
        coordinate_id = (self.coordinate_id + ":mask:" + hashlib.sha256(mask[0].tobytes()).hexdigest()) if common_mask else None
        return {"values": scores, "coverage": coverage, "measured_genes": counts,
                "coordinate_id": coordinate_id, "base_program_id": self.coordinate_id,
                "coordinate_comparable": common_mask,
                "interpretation": "measured-subset program statistic"}
