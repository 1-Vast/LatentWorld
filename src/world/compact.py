"""A low-rank RNA comparator for ordered population-mean histories."""
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from src import __version__


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            torch.save({**payload, 'software_version': __version__}, stream)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class CompactPopulationPredictor(nn.Module):
    """Share a residual affine latent transition across steps of a population series.

    Inputs and predictions use the caller's expression units and feature order.
    Training-only stage means are optional. When enabled, the caller must supply
    a known starting stage and the requested destinations must be covered.
    """

    def __init__(self, features, rank, stages, *, phase_means=True, shrink=True):
        super().__init__()
        self.features = tuple(features)
        self.rank = rank
        self.stages = stages
        self.phase_means = phase_means
        self.shrink = shrink
        genes = len(self.features)
        if len(set(self.features)) != genes or any(
            not isinstance(f, str) or not f.strip() for f in self.features
        ):
            raise ValueError("feature names must be unique nonempty strings")
        if type(rank) is not int or not 1 <= rank <= genes or type(stages) is not int or stages < 2:
            raise ValueError("rank must fit the measured panel and at least two stages are required")
        self.encoder = nn.Linear(genes, rank, bias=False)
        self.change = nn.Linear(rank + 1, rank)
        nn.init.zeros_(self.change.weight)
        nn.init.zeros_(self.change.bias)
        if shrink:
            self.gain = nn.Parameter(torch.tensor(0.0))
        self.decoder = nn.Linear(rank, genes)
        self.register_buffer("center", torch.zeros(stages, genes))
        self.register_buffer("zmean", torch.zeros(rank))
        self.register_buffer("zscale", torch.ones(rank))

    @torch.no_grad()
    def initialize(self, x):
        """Initialize the bottleneck and linear reconstruction on the fit histories."""
        if x.ndim != 3 or x.shape[1:] != self.center.shape or not torch.isfinite(x).all() or not len(x):
            raise ValueError("finite training histories [population, stage, feature] required")
        if len(x) * self.stages < self.rank:
            raise ValueError("not enough population snapshots for the selected rank")
        self.center.copy_(x.mean(0) if self.phase_means else torch.zeros_like(x[0]))
        y = (x - self.center).reshape(-1, len(self.features))
        self.encoder.weight.copy_(torch.linalg.svd(y, full_matrices=False)[2][: self.rank])
        z = self.encoder(y)
        self.zmean.copy_(z.mean(0))
        self.zscale.copy_(z.std(0).clamp_min(0.015))
        q = (z - self.zmean) / self.zscale
        coef = torch.linalg.solve(
            q.T @ q + 0.04 * len(q) * torch.eye(self.rank, device=q.device), q.T @ (y - y.mean(0))
        )
        self.decoder.weight.copy_(coef.T)
        self.decoder.bias.copy_(y.mean(0))

    def encode(self, x, stage):
        offset = self.center[stage] if self.phase_means else 0.0
        return (self.encoder(x - offset) - self.zmean) / self.zscale

    def step(self, state, elapsed_hours):
        clock = torch.log1p(elapsed_hours[:, None]) / 6
        delta = self.change(torch.cat((state, clock), dim=-1))
        advanced = state + delta
        # Interpolate between the previous and proposed states at every step.
        return state + self.gain.sigmoid() * (advanced - state) if self.shrink else advanced

    def decode(self, state, stage):
        offset = self.center[stage] if self.phase_means else 0.0
        return offset + self.decoder(state)

    @staticmethod
    def _hours(value, batch, device):
        hours = torch.as_tensor(value, dtype=torch.float32, device=device)
        if hours.ndim == 1:
            hours = hours[None].expand(batch, -1)
        if (
            hours.ndim != 2
            or hours.shape[0] != batch
            or hours.shape[1] < 1
            or not torch.isfinite(hours).all()
            or (hours < 0).any()
        ):
            raise ValueError("finite nonnegative elapsed hours [steps] or [population, steps] required")
        return hours

    def _roll(self, x, hours, stage):
        z = self.encode(x, stage)
        predictions = []
        for j, t in enumerate(hours.unbind(1), 1):
            z = self.step(z, t)
            predictions.append(self.decode(z, stage + j))
        return torch.stack(predictions, dim=1)

    @torch.no_grad()
    def predict(self, initial, elapsed_hours, *, start_stage=0, feature_names=None):
        """Return RNA [batch, steps, features], initialized by observed RNA only."""
        if feature_names is not None and tuple(feature_names) != self.features:
            raise ValueError("input feature names or order differ from the fitted schema")
        x = torch.as_tensor(initial, dtype=self.center.dtype, device=self.center.device)
        if x.ndim == 1:
            x = x[None]
        if x.ndim != 2 or x.shape[1] != len(self.features) or not len(x) or not torch.isfinite(x).all():
            raise ValueError("finite initial RNA [batch, features] required")
        hours = self._hours(elapsed_hours, len(x), x.device)
        if (
            type(start_stage) is not int
            or start_stage < 0
            or (self.phase_means and start_stage + hours.shape[1] >= self.stages)
        ):
            raise ValueError("requested phase exceeds the fitted reference")
        return self._roll(x, hours, start_stage)

    def predict_with_clock(self, initial, elapsed_hours, *, clock, condition_id, start_stage=None,
                           feature_names=None):
        """Run measured schedule candidates on the same fitted transition and decoder."""
        names = self.features if feature_names is None else tuple(feature_names)
        if names != self.features or len(clock.times) != self.stages:
            raise ValueError("clock and input must match the model's fitted feature and stage axes")
        x = torch.as_tensor(initial, dtype=self.center.dtype, device=self.center.device)
        return clock.rollout(x, elapsed_hours, feature_names=names, condition_id=condition_id,
                             encode=self.encode, step=self.step, decode=self.decode,
                             start_stage=start_stage)

    def continue_with_clock(self, previous, elapsed_hours, *, clock):
        """Continue on the same fitted clock using the previous candidate states."""
        return clock.continue_rollout(previous, elapsed_hours, step=self.step, decode=self.decode)

    @classmethod
    def fit(
        cls,
        histories,
        elapsed_hours,
        *,
        feature_names,
        rank,
        steps=100,
        seed=19,
        lr=0.003,
        phase_means=True,
        multistep=True,
        shrink=True
    ):
        x = torch.as_tensor(histories, dtype=torch.float32)
        if (
            x.ndim != 3
            or not len(x)
            or type(steps) is not int
            or steps < 1
            or not isfinite(lr)
            or lr <= 0
        ):
            raise ValueError("population histories and a positive training budget required")
        hours = cls._hours(elapsed_hours, len(x), x.device)
        if hours.shape[1] != x.shape[1] - 1:
            raise ValueError("one time interval per adjacent pair of snapshots required")
        with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
            torch.manual_seed(seed)
            model = cls(feature_names, rank, x.shape[1], phase_means=phase_means, shrink=shrink).to(
                x.device
            )
            model.initialize(x)
            optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.001)
            rng = torch.Generator().manual_seed(9000 + seed)
            for _ in range(steps):
                ids = torch.randint(0, len(x), (24,), generator=rng).to(x.device)
                y, t = x[ids], hours[ids]
                stage = torch.arange(model.stages - 1, device=x.device).repeat(len(y))
                source = y[:, :-1].reshape(-1, len(model.features))
                pred = model.decode(
                    model.step(model.encode(source, stage), t.reshape(-1)), stage + 1
                ).reshape_as(y[:, 1:])
                loss = (pred - y[:, 1:]).square().mean()
                if multistep:
                    loss = loss + 0.5 * (model._roll(y[:, 0], t, 0) - y[:, 1:]).square().mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
        return model.eval()

    def save(self, path):
        payload = dict(
            version=1,
            feature_names=list(self.features),
            rank=self.rank,
            stages=self.stages,
            phase_means=self.phase_means,
            shrink=self.shrink,
            state=self.state_dict(),
        )
        save_checkpoint(path, payload)

    @classmethod
    def load(cls, path):
        d = torch.load(Path(path), map_location="cpu", weights_only=True)
        if d.get("format") == "lcwm.physical-time.v1":
            from .physical_time import PhysicalTimeTransition
            return PhysicalTimeTransition.from_checkpoint(d)
        if "format" in d or d.get("version") != 1:
            raise ValueError("Unsupported compact population checkpoint version")
        model = cls(
            d["feature_names"], d["rank"], d["stages"], phase_means=d["phase_means"], shrink=d["shrink"]
        )
        model.load_state_dict(d["state"])
        return model.eval()
