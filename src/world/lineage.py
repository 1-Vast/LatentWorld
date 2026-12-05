"""Joint terminal fates for recovered descendants of one known lineage."""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class CloneFateState:
    """One random composition is shared by all descendants in a simulated clone."""

    components: np.ndarray
    weights: np.ndarray
    _log_weights: np.ndarray | None = field(default=None, repr=False, compare=False)

    def marginal(self):
        return self.weights @ self.components

    def pair(self):
        return (self.components.T * self.weights) @ self.components

    def observe(self, counts):
        """Update the shared composition with observed sisters from this clone and terminal window.

        The returned state predicts additional descendants. Each observed cell should
        be counted once, including when observations are supplied in successive calls.
        """
        n = np.asarray(counts)
        if (n.shape != (self.components.shape[1],) or n.dtype.kind not in "iuf"
                or not np.isfinite(n).all() or (n < 0).any() or (n != np.floor(n)).any()):
            raise ValueError("provide one nonnegative integer count per fate")
        seen = n > 0
        if not seen.any():
            return self
        possible = self.weights > 0 if self._log_weights is None else np.isfinite(self._log_weights)
        keep = possible & (self.components[:, seen] > 0).all(1)
        if not keep.any():
            raise ValueError("observed fates have zero joint probability under this clone state")
        components = self.components[keep]
        prior = np.log(self.weights[keep]) if self._log_weights is None else self._log_weights[keep]
        log_weights = prior + np.log(components[:, seen]) @ n[seen]
        log_weights -= log_weights.max()
        weights = np.exp(log_weights)
        return CloneFateState(components, weights / weights.sum(), log_weights)

    def sample_counts(self, descendants, draws, rng):
        """Draw clone compositions conditional on a given positive number of descendants."""
        if type(descendants) is not int or descendants < 1 or type(draws) is not int or draws < 1:
            raise ValueError("descendants and draws must be positive integers")
        chosen = rng.choice(len(self.weights), size=draws, p=self.weights)
        return rng.multinomial(descendants, self.components[chosen])


@dataclass(frozen=True)
class CloneFateReference:
    """Training-clone fate compositions for a specific condition and time window."""

    templates: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, clone_counts, *, shrinkage=0.25, background_weight=0.2):
        """Give each training clone one vote. Columns must share the model's fate order.

        Each row can be observed counts or a normalized composition. For split
        samples, supply the mean of the sample-specific frequency vectors if
        samples should have equal weight within a clone.
        """
        counts = np.asarray(clone_counts, dtype=np.float64)
        if counts.ndim != 2 or min(counts.shape) < 1:
            raise ValueError("provide a nonempty clone-by-fate matrix")
        if not np.isfinite(counts).all() or (counts < 0).any() or (counts.sum(1) <= 0).any():
            raise ValueError("every clone needs finite nonnegative counts and a positive total")
        if not (0 <= shrinkage <= 1 and 0 <= background_weight <= 1):
            raise ValueError("shrinkage and background_weight must be in [0,1]")
        observed = counts / counts.sum(1, keepdims=True)
        background = observed.mean(0) + 1e-5 / counts.shape[1]
        background /= background.sum()
        templates = np.vstack(((1 - shrinkage) * observed + shrinkage * background, background))
        weights = np.full(len(templates), (1 - background_weight) / len(observed))
        # Keep a full-support reference even when training misses a rare fate.
        weights[-1] = background_weight + 1e-5
        return cls(templates, weights / weights.sum())

    def condition(self, marginal):
        """Keep the upstream single-descendant forecast and add lineage dependence."""
        p = np.asarray(marginal, dtype=np.float64)
        if (p.shape != (self.templates.shape[1],) or not np.isfinite(p).all()
                or (p < 0).any() or not np.isclose(p.sum(), 1, atol=1e-6, rtol=0)):
            raise ValueError("provide a probability vector in the training fate order")
        p = p / p.sum()
        active = p > 0
        reference = (self.templates.T * self.weights) @ self.templates
        scale = active.astype(float)
        for _ in range(1000):
            current = scale * (reference @ scale)
            if np.max(np.abs(current - p)) < 1e-12:
                break
            scale[active] *= np.sqrt(p[active] / current[active])
        else:
            raise ArithmeticError("could not match the supplied single-descendant marginal")
        tilted = self.templates * scale
        mass = tilted.sum(1)
        keep = (mass > 0) & (self.weights > 0)
        weights = self.weights[keep] * mass[keep] ** 2
        return CloneFateState(tilted[keep] / mass[keep, None], weights / weights.sum())
