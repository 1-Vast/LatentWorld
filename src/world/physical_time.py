"""Physical-time transitions and origin evidence for measured culture protocols."""
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass(frozen=True)
class TimedPopulation:
    hours: np.ndarray
    probability: np.ndarray
    coordinates: np.ndarray
    residual: np.ndarray
    condition_id: str


@dataclass(frozen=True)
class ScheduledRollout:
    """One elapsed-time path per candidate origin, retained before averaging."""

    start_stages: np.ndarray
    target_stages: np.ndarray
    probability: np.ndarray
    expression: torch.Tensor
    origin_states: tuple
    states: tuple
    _clock: "StageClock" = field(repr=False)
    _log_mass: np.ndarray = field(repr=False)
    _duration_template: torch.Tensor = field(repr=False)

    def mean(self):
        mass = torch.as_tensor(self.probability, dtype=self.expression.dtype, device=self.expression.device)
        return (self.expression * mass[:, :, None, None]).sum(dim=1)


class StageClock:
    """Fit RNA evidence for origins on one measured, ordered population schedule."""

    def __init__(self, times, reference, scale, temperature, features, condition_id, anchor_counts, unanchored_count):
        self.times = times
        self.reference = reference
        self.scale = scale
        self.temperature = temperature
        self.features = tuple(features)
        self.condition_id = condition_id
        self.anchor_counts = anchor_counts
        self.unanchored_count = unanchored_count

    @classmethod
    def fit(cls, histories, observation_hours, *, feature_names, condition_id):
        x = np.asarray(histories, dtype=float)
        times = np.asarray(observation_hours, dtype=float)
        if x.ndim != 3 or not all(x.shape):
            raise ValueError("finite population histories [history, time, named RNA feature] required")
        if (times.shape != (x.shape[1],) or len(times) < 2
                or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
            raise ValueError("observation hours must increase strictly on a shared measured schedule")
        return cls.fit_snapshots(x.reshape(-1, x.shape[-1]), np.tile(times, len(x)),
                                 feature_names=feature_names, condition_id=condition_id)

    @classmethod
    def fit_snapshots(cls, snapshots, observation_hours, *, feature_names, condition_id):
        """Fit from independent snapshots using dated rows only; NaN marks an undated row."""
        x = np.asarray(snapshots, dtype=float)
        labels = np.asarray(observation_hours, dtype=float)
        features = tuple(feature_names)
        if (x.ndim != 2 or not all(x.shape) or len(features) != x.shape[1]
                or len(set(features)) != len(features)
                or not all(isinstance(name, str) and name.strip() for name in features)):
            raise ValueError("population snapshots [row, named RNA feature] required")
        if labels.shape != (len(x),) or np.isinf(labels).any():
            raise ValueError("one finite observation hour or NaN is required per snapshot")
        if not isinstance(condition_id, str) or not condition_id.strip():
            raise ValueError("a named culture condition is required")
        dated = np.isfinite(labels)
        times, stages, counts = np.unique(labels[dated], return_inverse=True, return_counts=True)
        if len(times) < 2:
            raise ValueError("at least two distinct dated hours are required to anchor a measured schedule")
        anchored = x[dated]
        if not np.isfinite(anchored).all():
            raise ValueError("dated population snapshots require finite RNA")
        reference = np.stack([anchored[stages == stage].mean(axis=0) for stage in range(len(times))])
        scale = np.maximum(.05, anchored.std(axis=0))
        errors = np.mean(((anchored - reference[stages]) / scale)**2, axis=-1)
        diameter = np.mean(((reference[-1] - reference[0]) / scale)**2)
        temperature = max(.01, .025 * diameter, .25 * np.median(errors))
        return cls(times, reference, scale, temperature, features, condition_id, counts, int((~dated).sum()))

    def _paths(self, elapsed_hours, candidates):
        durations = np.asarray(elapsed_hours, dtype=float)
        if (durations.ndim != 1 or not len(durations)
                or not np.isfinite(durations).all() or (durations < 0).any()):
            raise ValueError("finite nonnegative elapsed hours [steps] required")
        requested = np.cumsum(durations)
        paths, keep = [], []
        for index, start in enumerate(candidates):
            offsets = self.times[start:] - self.times[start]
            matches = np.isclose(offsets[:, None], requested[None, :], rtol=1e-10, atol=1e-8)
            if np.all(matches.sum(axis=0) == 1):
                paths.append([start, *(start + matches.argmax(axis=0))])
                keep.append(index)
        if not paths:
            raise ValueError("no measured schedule path matches the requested elapsed hours")
        return np.asarray(paths), np.asarray(keep)

    @torch.no_grad()
    def rollout(self, initial, elapsed_hours, *, feature_names, condition_id, encode, step, decode,
                start_stage=None, use_rna=True):
        """Use observed calendar edges for each origin and carry its own predicted state."""
        if tuple(feature_names) != self.features or condition_id != self.condition_id:
            raise ValueError("culture condition or RNA feature order differs from the fitted clock")
        x = torch.as_tensor(initial)
        if x.ndim == 1:
            x = x[None]
        if (x.ndim != 2 or not len(x) or x.shape[1] != len(self.features)
                or not x.is_floating_point() or not torch.isfinite(x).all()):
            raise ValueError("finite starting population RNA [population, feature] required")
        if start_stage is None:
            candidates = range(len(self.times))
        elif type(start_stage) is int and 0 <= start_stage < len(self.times):
            candidates = (start_stage,)
        else:
            raise ValueError("start_stage must be a stage on the measured schedule")
        paths, _ = self._paths(elapsed_hours, candidates)
        origins = paths[:, 0]
        log_mass = np.zeros((len(x), len(origins)))
        if use_rna and len(origins) > 1:
            evidence_rna = x.to(device="cpu", dtype=torch.float64).numpy()
            delta = (evidence_rna[:, None] - self.reference[origins]) / self.scale
            log_mass = -np.mean(delta**2, axis=-1) / (2 * self.temperature)
        origin_states = tuple(encode(x, int(start)) for start in origins)
        return self._advance(paths, origins, origin_states, origin_states, log_mass,
                             x.new_empty((len(x),)), step, decode)

    @torch.no_grad()
    def continue_rollout(self, previous, elapsed_hours, *, step, decode):
        """Condition on the longer measured schedule and advance the retained states."""
        if not isinstance(previous, ScheduledRollout) or previous._clock is not self:
            raise ValueError("continuation requires the original fitted clock")
        paths, keep = self._paths(elapsed_hours, previous.target_stages[:, -1])
        return self._advance(paths, previous.start_stages[keep],
                             tuple(previous.origin_states[k] for k in keep),
                             tuple(previous.states[k][-1] for k in keep),
                             previous._log_mass[:, keep], previous._duration_template, step, decode)

    def _advance(self, paths, origins, origin_states, start_states, log_mass, duration_template, step, decode):
        probability = np.exp(log_mass - log_mass.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        forecasts, candidate_states = [], []
        for (start, *targets), state in zip(paths.tolist(), start_states, strict=True):
            previous = start
            outcomes, states = [], []
            for target in targets:
                for stage in range(previous, target):
                    hours = torch.full_like(duration_template, float(self.times[stage + 1] - self.times[stage]))
                    state = step(state, hours)
                outcomes.append(decode(state, target))
                states.append(state)
                previous = target
            forecasts.append(torch.stack(outcomes, dim=1))
            candidate_states.append(tuple(states))
        return ScheduledRollout(origins, paths[:, 1:], probability,
                                torch.stack(forecasts, dim=1), origin_states, tuple(candidate_states),
                                self, log_mass, duration_template)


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
