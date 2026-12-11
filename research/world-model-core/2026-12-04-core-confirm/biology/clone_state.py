"""A calibrated, exchangeable state for descendants of one previously unseen lineage."""
from dataclasses import dataclass

import numpy as np


@dataclass
class CloneFateState:
    components: np.ndarray
    probabilities: np.ndarray

    @classmethod
    def from_pair_reference(cls, marginal, reference, weights):
        """Use one early-RNA marginal and nonnegative training-clone fate templates."""
        p = np.asarray(marginal, dtype=float)
        if p.ndim != 1 or np.any(p < 0) or not np.isclose(p.sum(), 1):
            raise ValueError("The fate marginal must be a probability vector.")
        f = np.asarray(reference, dtype=float)
        w = np.asarray(weights, dtype=float)
        if f.ndim != 2 or f.shape != (len(w), len(p)) or np.any(f < 0) or np.any(w < 0):
            raise ValueError("One nonnegative weight is required per fate template.")
        if not np.allclose(f.sum(1), 1) or not np.any(w > 0):
            raise ValueError("Templates must be probability vectors with positive total weight.")
        active = p > 0
        if not np.any((f[:,active] > 0).all(1) & (w > 0)):
            raise ValueError("Include a positive background template spanning supported fates.")
        base = (f.T*w)@f
        scale = np.ones(len(p))
        scale[~active] = 0
        for _ in range(500):
            margin = scale*(base@scale)
            if np.max(np.abs(margin-p)) < 1e-11:
                break
            scale[active] *= np.sqrt(p[active]/margin[active])
        else:
            raise ArithmeticError("Marginal balancing failed to converge.")
        scaled = f*scale
        mass = scaled.sum(1)
        use = (mass > 0) & (w > 0)
        prob = w[use]*mass[use]**2
        return cls(scaled[use]/mass[use,None], prob/prob.sum())

    def marginal(self):
        return self.probabilities@self.components

    def pair(self):
        return (self.components.T*self.probabilities)@self.components

    def sample(self, descendants, draws, rng):
        """Return count vectors. Each draw samples one latent template for the whole clone."""
        templates = rng.choice(len(self.probabilities), p=self.probabilities, size=draws)
        return np.stack([rng.multinomial(descendants, self.components[j]) for j in templates])
