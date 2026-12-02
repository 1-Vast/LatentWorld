"""Latent population model with endpoint generation and reusable state transitions."""
import copy
import math
import torch
from torch import nn
from .config import WorldConfig
from .encoder import GeneEncoder, PopulationEncoder
from .generative import RepresentationDecoder, LatentFlow
from .blocks import masked_mean
from .transition import ProgramAnchoredTransition


class LatentWorld(nn.Module):
    def __init__(self, c: WorldConfig, gene_groups=None, program_matrix=None):
        super().__init__()
        self.config = c
        self.encoder = GeneEncoder(c, gene_groups, program_matrix)
        self.teacher = copy.deepcopy(self.encoder).requires_grad_(False)
        self.decoder = RepresentationDecoder(c)
        self.population = PopulationEncoder(c)
        self.mask_predictor = nn.Sequential(nn.Linear(c.width, c.width), nn.GELU(), nn.Linear(c.width, c.width))
        self.action = nn.Linear(c.action_dim, c.width)
        self.action_type = nn.Parameter(torch.zeros(1, 1, c.width))
        self.transition = ProgramAnchoredTransition(c)
        self.flow = LatentFlow(c)
        self.register_buffer('latent_mean', torch.zeros(c.latent))
        self.register_buffer('latent_std', torch.ones(c.latent))
        self.register_buffer('calibrated', torch.tensor(False))
        self.register_buffer('spatial_endpoint_fitted', torch.tensor(False))

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def ema(self, decay=.99):
        for teacher, student in zip(self.teacher.parameters(), self.encoder.parameters()):
            teacher.lerp_(student, 1 - decay)

    def encode(self, source):
        z, _ = self.encoder(source['x'], source['observed'])
        return z.masked_fill(~source['valid'][..., None], 0)

    def normalize(self, z):
        return (z - self.latent_mean) / self.latent_std

    def decode(self, z):
        return self.decoder(z * self.latent_std + self.latent_mean)

    def initial_state(self, source):
        """Encode the observed starting RNA once. Optional source geometry stays fixed."""
        valid = source["valid"]
        if valid.dtype != torch.bool or valid.ndim != 2 or not valid.any(1).all():
            raise ValueError("nonempty source sets required")
        z = self.normalize(self.encode(source)).masked_fill(~valid[..., None], 0)
        context = self.population.context(source.get("context"), source.get("context_mask"),
                                          (len(z), self.config.width), z)
        state = {"z": z, "valid": valid, "context": context}
        for name in ("coords", "coord_valid"):
            if name in source:
                state[name] = source[name]
        if source.get("source_time_hours") is not None:
            state["source_time_hours"] = source["source_time_hours"]
        return state

    @staticmethod
    def state_mean(state):
        """Mean of valid population members in the calibrated latent coordinates."""
        return masked_mean(state["z"], state["valid"])

    def step(self, state, action, null_action, *, elapsed_hours, event, source_kind="pretreatment"):
        """Advance latent support points by one recorded interval, preserving source context.

        Event codes: 0 natural, 1 apply, 2 continue, 3 withdraw. The action and
        reference are the active and null tokens for this interval. Use a null
        active token during withdrawal. The points represent a population and
        acquire no measured cross-time cell identities through this operation.
        """
        if event is None:
            raise ValueError("each transition requires an event code")
        out = self.transition(state["z"], state["valid"], action, null_action,
                              coords=state.get("coords"), coord_valid=state.get("coord_valid"),
                              context=state.get("context"), source_kind=source_kind,
                              elapsed_hours=elapsed_hours, event=event, source_time_hours=state.get("source_time_hours"))
        result = {**state, "z": out["node_mean"]}
        if "source_time_hours" in state:
            if elapsed_hours is None:
                result.pop("source_time_hours")
            else:
                result["source_time_hours"] = state["source_time_hours"] + elapsed_hours
        return result

    def rollout(self, state, actions, null_actions, *, elapsed_hours, events,
                source_kind="pretreatment"):
        """Return successive predicted states using time-major sequences of step inputs.

        Pass None for elapsed_hours if all intervals are unknown; individual
        entries of the time-major sequence may likewise be None.
        """
        count = len(actions)
        if (not count or len(null_actions) != count or len(events) != count
                or (elapsed_hours is not None and len(elapsed_hours) != count)):
            raise ValueError("provide one action, reference, event and optional duration per step")
        path = []
        for i in range(count):
            state = self.step(state, actions[i], null_actions[i], event=events[i],
                              elapsed_hours=None if elapsed_hours is None else elapsed_hours[i],
                              source_kind=source_kind if i==0 else "pretreatment")
            path.append(state)
        return path

    @torch.no_grad()
    def population_state(self, source):
        """Read normalized latent means for an equal-step population transition.

        Use the same eval-mode encoder, calibration and feature panel for every
        training and query population.
        """
        if self.encoder.training:
            raise RuntimeError('population_state requires an eval-mode encoder')
        valid = source['valid']
        if valid.dtype != torch.bool or valid.ndim != 2 or not valid.any(1).all():
            raise ValueError('nonempty source sets required')
        return masked_mean(self.normalize(self.encode(source)), valid)

    def _condition(self, source, action, null_action=None, source_kind='contemporaneous_control', spatial_mode='real'):
        valid = source['valid']
        if valid.dtype != torch.bool or not valid.any(1).all():
            raise ValueError('nonempty source sets required')
        if action.ndim != 3 or action.shape[0] != valid.shape[0] or action.shape[-1] != self.config.action_dim or not torch.isfinite(action).all():
            raise ValueError('action must be finite [B,A,action_dim]')
        if null_action is None:
            # Low-level fallback only. Drug wrapper supplies its vehicle token.
            null_action = torch.zeros_like(action)
        raw = self.encode(source)
        z = self.normalize(raw).masked_fill(~valid[..., None], 0)
        coords, cv = source.get('coords'), source.get('coord_valid')
        if spatial_mode not in ('real', 'shuffle', 'off'):
            raise ValueError('spatial_mode')
        if spatial_mode == 'off':
            coords, cv = None, None
        elif spatial_mode == 'shuffle' and coords is not None:
            coords = coords.clone()
            cv = valid if cv is None else cv
            for b in range(len(valid)):
                ids = torch.where(cv[b])[0]
                coords[b, ids] = coords[b, ids[torch.randperm(len(ids), device=coords.device)]]
        slots, _ = self.population(raw, valid, coords, source.get('paired'), source.get('paired_mask'),
                                   source.get('context'), source.get('context_mask'), cv)
        # Direct/self branch never sees pooled spatial messages. The external
        # sample context is allowed; the flow memory can still use observed niche.
        direct_context = self.population.context(source.get('context'), source.get('context_mask'),
                                                 (len(valid), self.config.width), raw)
        info = self.transition(z, valid, action, null_action, coords=coords, coord_valid=cv,
                               context=direct_context, source_kind=source_kind, spatial_mode='real',
                               elapsed_hours=source.get('elapsed_hours'), event=source.get('event'),
                               source_time_hours=source.get('source_time_hours'))
        memory = torch.cat([slots, self.action(action) + self.action_type], 1)
        return info, memory

    def condition_on(self, source, action, null_action=None, source_kind='contemporaneous_control', spatial_mode='real'):
        info, memory = self._condition(source, action, null_action, source_kind, spatial_mode)
        return info['mean'], memory

    def forward(self, source, action, n=64, steps=12, noise=None, null_action=None,
                source_kind='contemporaneous_control', spatial_mode='real'):
        info, memory = self._condition(source, action, null_action, source_kind, spatial_mode)
        residual = self.flow.sample(memory, n, steps, noise)
        if self.config.center_samples:
            # Moment-constrained exchangeable population draws, NOT iid draws.
            # A singleton is the deterministic latent-mean readout.
            residual = residual - residual.mean(1, keepdim=True)
            if n > 1:
                residual = residual * math.sqrt(n / (n - 1))
        z = info['mean'][:, None] + residual
        return {'latent': z, 'expression': self.decode(z), 'anchor': info['mean'],
                'baseline_anchor': masked_mean(info['baseline'], source['valid']),
                'effect_self': masked_mean(info['delta_self'], source['valid']),
                'effect_neighbor': masked_mean(info['delta_neighbor'], source['valid'])}

    def imagine_spatial(self, source, action, null_action=None, source_kind='contemporaneous_control',
                        allow_experimental=False, spatial_mode='real'):
        """Fixed-source-topology scenario, without births/deaths/migration.

        The fitted flag denotes spatial endpoint supervision, NOT causal validation.
        """
        if source.get('coords') is None:
            raise ValueError('real source coordinates required for a spatial scenario')
        if not bool(self.spatial_endpoint_fitted) and not allow_experimental:
            raise RuntimeError('spatial endpoint branch not fitted; allow_experimental=True is hypothesis generation only')
        info, _ = self._condition(source, action, null_action, source_kind, spatial_mode)
        return {**info, 'expression': self.decode(info['node_mean']),
                'coords': source['coords'], 'valid': source['valid'],
                'experimental': not bool(self.spatial_endpoint_fitted), 'topology': 'fixed_source'}

    def freeze_representation(self):
        for mod in (self.encoder, self.teacher, self.decoder, self.mask_predictor):
            mod.requires_grad_(False)
            mod.eval()

    def parameter_counts(self):
        return {'total': sum(p.numel() for p in self.parameters()),
                'trainable': sum(p.numel() for p in self.parameters() if p.requires_grad),
                'teacher': sum(p.numel() for p in self.teacher.parameters())}
