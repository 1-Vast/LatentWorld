"""A fixed-interval population transition on externally anchored coordinates."""
from dataclasses import dataclass

import numpy as np


@dataclass
class LocalTransition:
    drift: np.ndarray          # output x state
    offset: np.ndarray         # output
    forcing: np.ndarray        # action x output
    modulation: np.ndarray     # action x output x state

    def step(self, state, action):
        """Advance one interval. Leading sample dimensions broadcast."""
        state = np.asarray(state, dtype=float)
        action = np.asarray(action, dtype=float)
        change = np.einsum("...j,joi,...i->...o", action, self.modulation, state)
        return state @ self.drift.T + self.offset + action @ self.forcing + change

    def rollout(self, initial, schedule):
        """Take a common or per-sample action at each interval, time axis first."""
        state = np.asarray(initial, dtype=float)
        trajectory = []
        for action in schedule:
            state = self.step(state, action)
            trajectory.append(state)
        if not trajectory:
            return np.empty((0, *state.shape), dtype=float)
        return np.stack(trajectory)


def fit(state, action, future, mask, *, modulated):
    """Fit independent output regressions under fixed direct-action support.

    mask[j,o] allows action j to directly change coordinate o. Rank and the
    number of columns are returned per output in the coordinates supplied.
    """
    state, action, future = (np.asarray(x, dtype=float) for x in (state, action, future))
    mask = np.asarray(mask, dtype=bool)
    if state.ndim != 2 or future.shape != state.shape or action.ndim != 2:
        raise ValueError("Expected aligned matrices and the same source and target coordinates")
    rows, width = state.shape
    if action.shape[0] != rows or mask.shape != (action.shape[1], width) or rows == 0:
        raise ValueError("Check sample counts and action-by-output support")
    source = np.column_stack([np.ones(rows), state])
    drift = np.zeros((width, width))
    offset = np.zeros(width)
    forcing = np.zeros(mask.shape)
    modulation = np.zeros((*mask.shape, width))
    designs = []
    for out in range(width):
        active = np.flatnonzero(mask[:, out])
        blocks = [source]
        for j in active:
            strength = action[:, j, None]
            blocks.append(strength * source if modulated else strength)
        design = np.column_stack(blocks)
        coef, _, rank, singular = np.linalg.lstsq(design, future[:, out], rcond=None)
        offset[out], drift[out] = coef[0], coef[1:width+1]
        action_coefs = coef[width+1:].reshape(len(active), width+1 if modulated else 1)
        forcing[active, out] = action_coefs[:, 0]
        if modulated:
            modulation[active, out] = action_coefs[:, 1:]
        designs.append({"rank": int(rank), "columns": design.shape[1],
                        "smallest_singular": float(singular[-1])})
    return LocalTransition(drift, offset, forcing, modulation), designs
