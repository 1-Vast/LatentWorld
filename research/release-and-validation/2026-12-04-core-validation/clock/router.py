"""Mix predicted paths without observing intermediate or future RNA."""
from dataclasses import replace

import numpy as np
from scipy.special import softmax


class PhaseRouter:
    def __init__(self, clock, histories):
        self.clock = clock
        within = ((histories - clock.reference) / clock.scale).reshape(-1, histories.shape[-1])
        covariance = within.T @ within / len(within)
        self.precision = np.linalg.inv(.5 * covariance + .5 * np.eye(covariance.shape[0]))

    def evidence(self, x, origins):
        difference = (x[:, None] - self.clock.reference[origins]) / self.clock.scale
        denom = -2 * self.clock.temperature * x.shape[-1]
        ordinary = np.sum(difference * difference, axis=-1) / denom
        weighted = np.sum((difference @ self.precision) * difference, axis=-1) / denom
        return np.stack((ordinary, weighted), axis=0)

    @staticmethod
    def log_mass(evidence, fraction, sharpness):
        return sharpness * ((1-fraction)*evidence[0] + fraction*evidence[1])

    def reweight(self, rollout, x, fraction, sharpness):
        """Return the same native paths and a calibrated weight for each path."""
        logits = self.log_mass(self.evidence(x, rollout.start_stages), fraction, sharpness)
        return replace(rollout, probability=softmax(logits, axis=1), _log_mass=logits)
