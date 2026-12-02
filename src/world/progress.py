"""Read a frozen RNA-derived relative progress head in its fitted process and measurement units."""
import numpy as np


class ProgressHead:
    """Beta stage readout on named, normalized RNA, before world-model standardization."""

    def __init__(self, weights, level):
        if level not in ('cell', 'population'):
            raise ValueError('progress_level must match the training level: cell or population')
        if 'level' in weights and str(weights['level']) != level:
            raise ValueError('progress_level differs from fitted progress weights')
        self.level = level
        self.genes = np.asarray(weights['gene'])
        if self.genes.ndim != 1 or self.genes.dtype.kind != 'U' or not len(self.genes) or len(set(self.genes)) != len(self.genes):
            raise ValueError('progress head requires unique named genes')
        n = len(self.genes)
        self.center = np.asarray(weights['center'], dtype=float)
        self.scale = np.asarray(weights['scale'], dtype=float)
        basis = np.asarray(weights['basis'], dtype=float)
        pcscale = np.asarray(weights['pcscale'], dtype=float)
        wm, wc = (np.asarray(weights[key], dtype=float) for key in ('wm', 'wc'))
        multiplier = np.asarray(weights['multiplier'], dtype=float)
        if (self.center.shape != (n,) or self.scale.shape != (n,) or basis.ndim != 2
                or basis.shape != (n, pcscale.size) or pcscale.shape != (basis.shape[1],)
                or wm.shape != (len(pcscale) + 1,) or wc.shape != wm.shape or multiplier.shape != ()):
            raise ValueError('inconsistent progress weight dimensions')
        if (not all(np.isfinite(v).all() for v in (self.center, self.scale, basis, pcscale, wm, wc, multiplier))
                or np.any(self.scale <= 0) or np.any(pcscale <= 0) or multiplier <= 0):
            raise ValueError('invalid progress head scales or coefficients')
        self.projection = (basis / pcscale) @ np.column_stack((wm[1:], wc[1:]))
        self.bias = np.array([wm[0], wc[0]])
        self.multiplier = float(multiplier)

    @classmethod
    def load(cls, path, *, level):
        # The original training snapshots may also store large reference clouds;
        # stage inference only reads the eight parameter arrays listed above.
        with np.load(path, allow_pickle=False) as weights:
            return cls(weights, level)

    def summarize(self, rna, observed, valid, gene_names):
        """Return one mean and total variance per population; count cells with a measured head gene.

        A cell-trained head mixes the per-cell Beta distributions. A population-trained
        head reads the measured mean of each gene once. An unobserved row has zero
        eligible cells and NaN moments. Masked values and padded cells never contribute.
        """
        rna, observed, valid = map(np.asarray, (rna, observed, valid))
        genes = np.asarray(gene_names)
        if (rna.ndim != 3 or observed.shape != rna.shape or observed.dtype != bool
                or valid.shape != rna.shape[:2] or valid.dtype != bool
                or genes.shape != (rna.shape[-1],) or len(set(genes)) != len(genes)):
            raise ValueError('progress expects [B,N,G] RNA, boolean masks and unique gene names')
        lookup = {gene: i for i, gene in enumerate(genes)}
        dest = np.array([i for i, gene in enumerate(self.genes) if gene in lookup], dtype=int)
        if not len(dest):
            raise ValueError('RNA has no named gene in common with progress head')
        src = [lookup[g] for g in self.genes[dest]]
        values = rna[..., src]
        mask = observed[..., src] & valid[..., None]
        if not np.isfinite(values[mask]).all():
            raise ValueError('nonfinite measured progress RNA')
        contributing = mask.any(-1)
        count = contributing.sum(1)
        if self.level == 'population':
            present = mask.sum(1, keepdims=True)
            values = np.where(mask, values, 0.).sum(1, keepdims=True) / np.maximum(present, 1)
            mask = present > 0
        z = np.where(mask, values - self.center[dest], 0.) / self.scale[dest]
        linear = z @ self.projection[dest] + self.bias
        mean = .01 + .98 * np.exp(-np.logaddexp(0., -linear[..., 0]))
        concentration = np.exp(np.clip(linear[..., 1], -1., 8.)) * self.multiplier
        variance = mean * (1. - mean) / (1. + concentration)
        if self.level == 'cell':
            denom = np.maximum(count, 1)
            avg = np.where(contributing, mean, 0.).sum(1) / denom
            total = np.where(contributing, variance + (mean - avg[:, None])**2, 0.).sum(1) / denom
        else:
            avg, total = mean[:, 0], variance[:, 0]
        return {'mean': np.where(count, avg, np.nan), 'variance': np.where(count, total, np.nan),
                'valid_cells': count}
