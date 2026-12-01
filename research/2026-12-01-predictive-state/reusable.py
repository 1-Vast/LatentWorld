"""Research extension of the repository's population world, in the same coordinates."""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.world.model import LatentWorld


@dataclass(frozen=True)
class PopulationState:
    raw: torch.Tensor
    valid: torch.Tensor
    measured_views: dict


class ReusableWorld(LatentWorld):
    def encode(self, source):
        if "_encoded_state" in source:
            return source["_encoded_state"]
        return super().encode(source)

    def observe(self, source):
        raw = super().encode(source)
        views = {key: source[key] for key in ("coords", "coord_valid", "paired", "paired_mask")
                 if key in source}
        return PopulationState(raw, source["valid"], views)

    def step(self, state, action, *, reference, context=None, context_mask=None,
             n=64, steps=12, noise=None):
        """Advance one pretreatment interval under its known reference and context.

        The caller encodes known interval/protocol covariates in the checkpoint's
        context schema. Newly sampled cells do not inherit measured positions or pairs.
        """
        source = {**state.measured_views, "_encoded_state": state.raw, "valid": state.valid,
                  "context": context, "context_mask": context_mask}
        info, memory = self._condition(source, action, reference, source_kind="pretreatment")
        residual = self.flow.sample(memory, n, steps, noise)
        if self.config.center_samples:
            residual = residual - residual.mean(1, keepdim=True)
            if n > 1:
                residual = residual * math.sqrt(n / (n - 1))
        raw = (info["mean"][:, None] + residual) * self.latent_std + self.latent_mean
        valid = torch.ones(raw.shape[:2], dtype=torch.bool, device=raw.device)
        return PopulationState(raw, valid, {})

    def readout(self, state):
        return self.decoder(state.raw).masked_fill(~state.valid[..., None], 0)
