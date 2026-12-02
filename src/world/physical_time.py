"""A physical-time transition for population RNA in a measured culture protocol."""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class TimedPopulation:
    hours: np.ndarray
    probability: np.ndarray
    coordinates: np.ndarray
    residual: np.ndarray
    condition_id: str


class PhysicalTimeTransition:
    """Infer stable group coordinates at the origin and evolve their expression in hours."""

    def __init__(self, times, reference, loadings, half_life, features, condition_id):
        self.times = np.asarray(times, dtype=float)
        self.reference = np.asarray(reference, dtype=float)
        self.loadings = np.asarray(loadings, dtype=float)
        self.half_life = float(half_life)
        self.features = tuple(str(g) for g in features)
        self.condition_id = str(condition_id)

    @classmethod
    def fit(cls, histories, observation_hours, *, feature_names, condition_id, group_ids=None, rank=16):
        x = np.asarray(histories, dtype=float)
        t = np.asarray(observation_hours, dtype=float)
        genes = tuple(feature_names)
        if (x.ndim != 3 or min(x.shape) < 1 or len(genes) != x.shape[2] or len(set(genes)) != len(genes)
                or not all(isinstance(g, str) and g.strip() for g in genes) or not np.isfinite(x).all()):
            raise ValueError("finite population histories [history, time, named RNA feature] required")
        if (t.shape != (x.shape[1],) or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
            raise ValueError("observation hours must increase strictly on a shared measured schedule")
        if not isinstance(condition_id, str) or not condition_id.strip() or type(rank) != int or rank < 1:
            raise ValueError("a named culture condition and positive integer rank are required")
        weights = np.ones(len(x))
        if group_ids is not None:
            groups = np.asarray(group_ids)
            if groups.shape != (len(x),) or groups.dtype.kind != "U" or np.any(np.char.strip(groups) == ""):
                raise ValueError("one biological group ID per training history is required")
            _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
            weights = 1. / counts[idx]
        weights /= weights.sum()
        reference = np.einsum("b,bsg->sg", weights, x)
        centered = (x - reference) * np.sqrt(weights[:, None, None])
        _, s, vt = np.linalg.svd(centered.reshape(len(x), -1), full_matrices=False)
        k = min(rank, int(np.sum(s > max(1e-10, s[0] * 1e-10))))
        loadings = (s[:k, None] * vt[:k]).reshape(k, *reference.shape).transpose(1, 2, 0)
        # One reference history has no observable between-group covariance.
        half_life = np.median(np.diff(t)) * (4. if k else 1.)
        return cls(t, reference, loadings, half_life, genes, condition_id)

    def _at(self, hours):
        t = np.clip(hours, self.times[0], self.times[-1])
        j = np.searchsorted(self.times, t, side="right").clip(1, len(self.times)-1)
        f = ((t-self.times[j-1]) / (self.times[j]-self.times[j-1]))[..., None]
        mean = self.reference[j-1] + f * (self.reference[j]-self.reference[j-1])
        modes = self.loadings[j-1] + f[..., None] * (self.loadings[j]-self.loadings[j-1])
        return mean, modes

    def _locate(self, x, method, progress_head):
        if progress_head is not None:
            if progress_head.level != "population" or not set(progress_head.genes).issubset(self.features):
                raise ValueError("use a population progress head whose RNA features are measured at the origin")
            rna = x[:, None]
            summary = progress_head.summarize(rna, np.ones(rna.shape, bool),
                                              np.ones(rna.shape[:2], bool), self.features)
            # Project-fitted Beta heads encode the first/last physical dates at .05/.95.
            pos = np.clip((summary["mean"] - .05) / .9, 0., 1.)
            times = self.times[0] + (self.times[-1] - self.times[0]) * pos[:, None]
            return times, np.ones_like(times)
        rel = x[:, None, :] - self.reference
        if method == "nearest":
            times = self.times[np.mean(rel**2, axis=-1).argmin(1), None]
            return times, np.ones_like(times)
        if method != "curve":
            raise ValueError("missing phase method must be nearest or curve")
        directions = np.diff(self.reference, axis=0)
        squared = np.sum(directions**2, axis=-1)
        along = np.sum(rel[:, :-1] * directions, axis=-1) / np.maximum(squared, 1e-12)
        along = np.clip(along, 0, 1)
        distance = np.mean((rel[:, :-1] - along[..., None]*directions)**2, axis=-1)
        lengths = np.diff(self.times)
        log_weight = np.log(lengths) - distance / max(1e-8, .25*np.median(squared)/len(self.features))
        weight = np.exp(log_weight-log_weight.max(1, keepdims=True))
        return self.times[:-1] + along*lengths, weight/weight.sum(1, keepdims=True)

    def initial_state(self, initial, *, condition_id, feature_names, start_hours=None,
                      missing_phase="curve", progress_head=None):
        if condition_id != self.condition_id or tuple(feature_names) != self.features:
            raise ValueError("culture condition or RNA feature order differs from the fitted reference")
        x = np.atleast_2d(np.asarray(initial, dtype=float))
        if x.ndim != 2 or not len(x) or x.shape[1] != len(self.features) or not np.isfinite(x).all():
            raise ValueError("finite starting population RNA [population, feature] required")
        t = np.broadcast_to(np.asarray(np.nan if start_hours is None else start_hours, float), (len(x),))
        if np.isinf(t).any():
            raise ValueError("use NaN for an unknown origin or provide finite start hours")
        missing = np.isnan(t)
        if missing.any():
            locations, weights = self._locate(x[missing], missing_phase, progress_head)
            phase = np.broadcast_to(t[:, None], (len(x), locations.shape[1])).copy()
            probability = np.zeros_like(phase)
            probability[:, 0] = 1.
            phase[missing], probability[missing] = locations, weights
        else:
            phase = t[:, None].copy()
            probability = np.ones_like(phase)
        mean, modes = self._at(phase)
        delta = x[:, None, :] - mean
        k = modes.shape[-1]
        z = np.zeros((*phase.shape, k))
        if k:
            mt = modes.swapaxes(-1, -2)
            gram = mt @ modes
            penalty = np.maximum(1e-9, .05*np.trace(gram, axis1=-2, axis2=-1)/k)
            z = np.linalg.solve(gram + penalty[..., None, None]*np.eye(k), mt @ delta[..., None])[..., 0]
        residual = delta - (modes @ z[..., None])[..., 0]
        return TimedPopulation(phase, probability, z, residual, condition_id)

    def step(self, state, elapsed_hours):
        if state.condition_id != self.condition_id:
            raise ValueError("state belongs to a different culture condition")
        dt = np.broadcast_to(np.asarray(elapsed_hours, float), (len(state.hours),))[:, None]
        if not np.isfinite(dt).all() or (dt < 0).any():
            raise ValueError("elapsed hours must be finite and nonnegative")
        return TimedPopulation(state.hours+dt, state.probability, state.coordinates,
                               state.residual*np.exp2(-dt[..., None]/self.half_life), state.condition_id)

    def readout(self, state):
        mean, modes = self._at(state.hours)
        expression = mean + (modes @ state.coordinates[..., None])[..., 0] + state.residual
        return np.sum(state.probability[..., None]*expression, axis=1)

    def rollout(self, state, elapsed_hours):
        steps = np.asarray(elapsed_hours, float)
        if steps.ndim == 1:
            steps = np.broadcast_to(steps, (len(state.hours), len(steps)))
        if steps.ndim != 2 or steps.shape[0] != len(state.hours) or not steps.shape[1]:
            raise ValueError("expected planned durations [steps] or [population, steps]")
        means, times = [], []
        for dt in steps.T:
            state = self.step(state, dt)
            means.append(self.readout(state))
            times.append(np.sum(state.hours*state.probability, axis=1))
        return np.stack(means, axis=1), np.stack(times, axis=1)

    def save(self, path):
        from .compact import save_checkpoint
        payload = dict(format="lcwm.physical-time.v1", times=torch.from_numpy(self.times),
                       reference=torch.from_numpy(self.reference), loadings=torch.from_numpy(self.loadings),
                       half_life=self.half_life, features=list(self.features), condition=self.condition_id)
        save_checkpoint(path, payload)

    @classmethod
    def from_checkpoint(cls, payload):
        return cls(payload["times"],payload["reference"],payload["loadings"],payload["half_life"],
                   payload["features"],payload["condition"])
