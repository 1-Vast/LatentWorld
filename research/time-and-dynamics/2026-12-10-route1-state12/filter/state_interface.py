"""Research interface for an observed, predicted or updated RNA quantile state."""
from dataclasses import dataclass, replace

import numpy as np

from run import Q, advance as interval_map


@dataclass(frozen=True)
class PopulationState:
    population: str
    time_hours: float
    genes: tuple
    values: np.ndarray
    origin: str


def estimate(cells, gene_ids, population, time_hours):
    """Cells contain the ordered, measured panel in log1p(CP10k) expression."""
    cells = np.asarray(cells)
    genes = tuple(gene_ids)
    if not population or not np.isfinite(time_hours) or time_hours < 0:
        raise ValueError("A population identity and a valid protocol clock are required.")
    if (cells.ndim != 2 or not len(cells) or cells.shape[1] != len(genes)
            or len(set(genes)) != len(genes) or not genes
            or not np.isfinite(cells).all() or (cells < 0).any()):
        raise ValueError("Expected finite observed RNA on the complete ordered panel.")
    values = np.quantile(cells, Q, axis=0).T.ravel()
    return PopulationState(population, float(time_hours), genes, values, 'observed')


class IntervalFilter:
    """Natural transitions with one protocol clock and validation-selected scalar gain."""
    def __init__(self, checkpoint, feature_names):
        with np.load(checkpoint, allow_pickle=False) as fit:
            self.params = tuple(fit[k] for k in ('input_mean', 'input_scale', 'W'))
            self.gain = float(fit['k_scalar'])
            indices = fit['genes'][:len(self.params[0]) // len(Q)]
            self.genes = tuple(np.asarray(feature_names)[indices])
        if not 0 <= self.gain <= 1:
            raise ValueError("The stored observation gain must lie in [0, 1].")

    def predict(self, state, elapsed_hours):
        if state.genes != self.genes or not np.isfinite(elapsed_hours) or elapsed_hours < 0:
            raise ValueError("Use the fitted panel and a nonnegative elapsed time.")
        if elapsed_hours == 0:
            return state
        values = interval_map(self.params, state.values[None, :],
                              np.array([state.time_hours / 24]),
                              np.array([elapsed_hours / 24]))[0]
        return replace(state, values=values, time_hours=state.time_hours + elapsed_hours,
                       origin='predicted')

    def update(self, prior, observation):
        if (prior.origin != 'predicted' or observation.origin != 'observed'
                or prior.population != observation.population
                or prior.time_hours != observation.time_hours
                or prior.genes != self.genes or observation.genes != self.genes):
            raise ValueError("The new measurement must match the forecast identity, panel and time.")
        values = prior.values + self.gain * (observation.values - prior.values)
        return replace(prior, values=values, origin='updated')
