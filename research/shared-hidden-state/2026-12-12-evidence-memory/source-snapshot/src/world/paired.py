"""Experimental support-conditioned transition on aligned population coordinates.

The model uses paired *reference* populations for each interval. All query
states retain the three seed trajectories. Readouts alone average them.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F


def _rows(x, width):
    x = torch.as_tensor(x, dtype=torch.float64, device="cpu").detach()
    if x.ndim != 2 or x.shape[1] != width or not len(x) or not torch.isfinite(x).all():
        raise ValueError("expected finite rows with the fitted coordinate width")
    return x


def _reference(x):
    center = x.mean(0)
    return center, (x - center).square().mean().sqrt().clamp_min(1e-8)


def _features(x, y, hours):
    a, b = x - x.mean(0), y - y.mean(0)
    xx, yy, xy = a.square().mean(0), b.square().mean(0), (a * b).mean(0)
    vx, vy = xx.mean().clamp_min(1e-12), yy.mean().clamp_min(1e-12)
    local = xy / ((xx + .01 * vx) * (yy + .01 * vy)).sqrt()

    def concentration(z):
        gram = z @ z.T
        return gram.norm() / gram.trace().clamp_min(1e-12)

    jump = ((y.mean(0) - x.mean(0)).square().mean() / (vx + vy)).sqrt()
    return torch.cat((torch.stack([(xy.mean() / (vx * vy).sqrt()).clamp(-1, 1),
                                   .5 * (vy / vx).log(), local.mean(), local.std(unbiased=False),
                                   jump.asinh(), concentration(a), concentration(b)]),
                      x.new_tensor([len(x), x.shape[1], hours / 24]).log() / x.new_tensor([4, 8, 4])))


def _frame(x, penalty):
    z = x - x.mean(0)
    z = z / (z.square().sum() / len(x)).sqrt().clamp_min(1e-12)
    u, s, vt = torch.linalg.svd(z, full_matrices=False)
    if len(x) <= x.shape[1]:
        s = torch.where(s.square() > 1e-11, s, 0.)
    norm = (s.square() + penalty).rsqrt()
    return u, vt, s * norm, penalty.sqrt() * norm - 1


@dataclass(frozen=True)
class _Edge:
    schema: tuple
    start: tuple
    end: tuple
    left: tuple
    right: tuple
    coefficients: tuple


class PairedPopulationTransition:
    """A frozen population rule. Supply rows from a single fixed encoder or RNA panel.

    Use the same names, units, encoder and calibration on both sides. References
    can link distinct support cohorts at a common cut. Each pair must refer to
    the same biological unit on both sides of one edge, in the same row order.
    Neither donor identity nor a query outcome is a feature. Computation is on CPU.
    """

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("format") != "lcwm.paired.population.v1" or data.get("seeds") != [61, 419, 2053]:
            raise ValueError("unsupported paired population checkpoint")
        return cls(data["weights"], sha256(path.read_bytes()).hexdigest())

    def __init__(self, weights, model_id):
        shapes = {"0.weight": (16, 10), "0.bias": (16,), "2.weight": (3, 16), "2.bias": (3,)}
        if len(weights) != 3 or any(
            set(w) != set(shapes) or any(tuple(w[k].shape) != shape or not torch.isfinite(w[k]).all()
                                         for k, shape in shapes.items()) for w in weights
        ):
            raise ValueError("invalid paired controller weights")
        self._weights = [{k: v.detach().cpu().double() for k, v in w.items()} for w in weights]
        self._model_id = model_id

    def fit_edge(self, source, target, *, elapsed_hours, feature_names,
                 source_reference=None, target_reference=None):
        """Prepare one supported interval. Reference arguments are optional row matrices."""
        names = tuple(feature_names)
        if not names or any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
            raise ValueError("expected unique nonempty coordinate names")
        x, y = _rows(source, len(names)), _rows(target, len(names))
        if len(x) < 2 or x.shape != y.shape or not 0 < elapsed_hours < float("inf"):
            raise ValueError("at least two aligned pairs and positive elapsed hours required")
        left = _reference(x if source_reference is None else _rows(source_reference, len(names)))
        right = _reference(y if target_reference is None else _rows(target_reference, len(names)))
        f = _features(x, y, elapsed_hours)
        logits = []
        for w in self._weights:
            h = F.silu(F.linear(f, w["0.weight"], w["0.bias"]))
            logits.append(F.linear(h, w["2.weight"], w["2.bias"]))
        delta, gate, reg = torch.stack(logits)[:, None, None, :].unbind(-1)
        r = torch.tanh(torch.atanh(f[0].clamp(-.995, .995)) + .75 * delta.tanh())
        alpha = gate.sigmoid()
        b = r.sign() * (alpha * r.abs() * (1 - r.abs())).sqrt()
        penalty = 4 * (3 * reg.tanh()).exp()
        return _Edge((self._model_id, names), left, right, _frame(x / left[1], penalty),
                     _frame(y / right[1], penalty), (r, b, 1 - alpha * r.abs()))

    def initial_state(self, observation, edge, *, feature_names):
        if edge.schema != (self._model_id, tuple(feature_names)):
            raise ValueError("model or coordinate order differs from the reference")
        center, scale = edge.start
        v = (_rows(observation, len(center)) - center) / scale
        v = v.unsqueeze(0).expand(len(self._weights), -1, -1).clone()
        return dict(schema=edge.schema, reference=edge.start, visible=v, history=torch.zeros_like(v))

    def step(self, state, edge):
        """Advance without modifying the saved prefix or using a query future."""
        if (edge.schema != state["schema"] or edge.schema[0] != self._model_id or
                not all(torch.allclose(x, y, atol=1e-12, rtol=1e-10)
                        for x, y in zip(edge.start, state["reference"]))):
            raise ValueError("incompatible model, coordinate order or cut reference")
        v, h = state["visible"], state["history"]
        u, vt, sample, residual = edge.left
        projected = v @ vt.T
        code = (projected * sample) @ u.T
        local = v + (projected * residual) @ vt
        r, b, d = edge.coefficients
        v, h = r * local + b * h, b * local + d * h
        u, vt, sample, residual = edge.right
        v = v + ((v @ vt.T) * residual + (code @ u) * sample) @ vt
        return dict(schema=edge.schema, reference=edge.end, visible=v, history=h)

    def observe(self, state, observation, *, feature_names, reset=False):
        """Replace the current readout. Reset also removes the history."""
        if state["schema"] != (self._model_id, tuple(feature_names)):
            raise ValueError("model or coordinate order differs from the saved state")
        center, scale = state["reference"]
        v = (_rows(observation, len(center)) - center) / scale
        if v.shape != state["visible"].shape[1:]:
            raise ValueError("observations must correspond to the saved query rows")
        history = torch.zeros_like(state["history"]) if reset else state["history"].clone()
        return dict(state, visible=v.unsqueeze(0).expand_as(history).clone(), history=history)

    @staticmethod
    def readout(state):
        """Return current population coordinates in the original reference units."""
        center, scale = state["reference"]
        return center + state["visible"].mean(0) * scale
