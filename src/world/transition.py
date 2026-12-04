"""Program-anchored, control-referenced endpoint transitions.

This is an independent implementation inspired by Celcomen's separation of
within-node and between-node associations, not its Gibbs model or a causal
identifiability theorem. The first ``groups`` latent coordinates must already be
fixed gene-program scores. Free neural residual heads cannot overwrite them.

The spatial graph uses observed source geometry. A trajectory reuses this
transition for each recorded action and physical interval. Fixed endpoint
protocols may lack timing. Source and target populations are sampled independently.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn

from .blocks import masked_mean
from .relations import spatial_weights


class AffinePopulationTransition:
    """Equal-step transition on fixed population-state coordinates.

    Fit from aligned population summaries across intervals. Cells within a
    summary can be sampled independently. The fitted law is shared across steps.
    Actions are exogenous numeric inputs supplied by the caller.
    """

    def __init__(self, source, action, target, *, rtol=1e-8):
        source = np.asarray(source, dtype=np.float64)
        action = np.asarray(action, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if (source.ndim != 2 or not all(source.shape) or target.shape != source.shape
                or action.ndim != 2 or len(action) != len(source)):
            raise ValueError("expected aligned source and target [rows, state] and action [rows, inputs]")
        if not all(np.isfinite(values).all() for values in (source, action, target)):
            raise ValueError("training states and actions must be finite")
        if not 0 < rtol < 1:
            raise ValueError("rtol must be in (0, 1)")

        design = np.column_stack((source, action, np.ones(len(source))))
        left, singular, right = np.linalg.svd(design, full_matrices=False)
        keep = singular > rtol * singular[0]
        if not keep.any() or not np.isfinite(singular).all():
            raise ValueError("training design exceeded the supported numeric range")
        self._basis = right[keep]
        self._inverse_singular = 1 / singular[keep]
        self._operator = (self._basis.T * self._inverse_singular) @ (left[:, keep].T @ target)
        self.state_dim = source.shape[1]
        self.action_dim = action.shape[1]
        self.rank = int(keep.sum())
        self.fit_residual = float(np.linalg.norm(design @ self._operator - target))
        self._state_gain = np.linalg.norm(self._operator[:self.state_dim], ord=2)
        self._support_tolerance = 64 * np.finfo(np.float64).eps * design.shape[1]

    def rollout(self, initial, actions, *, reference_initial=None, reference_actions=None,
                fitted_error=0., null_bound=None):
        """Return supported predictions, nominal values and optional error radii.

        Supply both reference arguments to predict trajectory differences under
        a shared operator. Otherwise predict absolute states. Index 0 is the
        first future step. Support is reported for the full state and stops
        after the first unsupported step, allowing for roundoff in projection.
        It refers to exact fit in the retained design, conditional on this
        affine law. Check fit residual and model assumptions separately.
        Unsupported rows in ``prediction`` are NaN. ``nominal`` contains the
        full minimum-norm rollout for diagnostics.

        The radii enclose deviations across operators whose changes on the
        retained training design have Frobenius norm at most fitted_error and
        whose coefficients in the discarded directions have Frobenius norm
        at most null_bound. These are deterministic sensitivity bounds.
        In a rank-deficient fit, supply null_bound to compute finite radii.
        Without it, radii are None even for numerical row-space matches.
        """
        initial = np.asarray(initial, dtype=np.float64)
        actions = np.asarray(actions, dtype=np.float64)
        if (initial.shape != (self.state_dim,) or actions.ndim != 2
                or actions.shape[1] != self.action_dim or not len(actions)):
            raise ValueError("expected initial [state] and nonempty actions [steps, inputs]")
        if (reference_initial is None) != (reference_actions is None):
            raise ValueError("provide both reference_initial and reference_actions")
        intercept = 1.
        if reference_initial is not None:
            reference_initial = np.asarray(reference_initial, dtype=np.float64)
            reference_actions = np.asarray(reference_actions, dtype=np.float64)
            if reference_initial.shape != initial.shape or reference_actions.shape != actions.shape:
                raise ValueError("reference states and actions must match query shapes")
            initial = initial - reference_initial
            actions = actions - reference_actions
            intercept = 0.
        if not np.isfinite(initial).all() or not np.isfinite(actions).all():
            raise ValueError("query states and actions must be finite")
        if not np.isfinite(fitted_error) or fitted_error < 0:
            raise ValueError("fitted_error must be finite and nonnegative")
        if null_bound is not None and (not np.isfinite(null_bound) or null_bound < 0):
            raise ValueError("null_bound must be finite and nonnegative")

        # Frobenius constraints imply the corresponding spectral-norm bounds.
        state_gain = self._state_gain + fitted_error * self._inverse_singular[-1]
        state_gain += 0. if null_bound is None else null_bound
        full_rank = self.rank == len(self._operator)
        nominal, supported, distances, radii = [], [], [], []
        prefix_supported = True
        radius = 0. if full_rank or null_bound is not None else None
        for action in actions:
            row = np.r_[initial, action, intercept]
            coordinates = row @ self._basis.T
            unseen = 0. if full_rank else np.linalg.norm(row - coordinates @ self._basis)
            scale = np.max(np.abs(row))
            distance = 0.
            if not full_rank and scale:
                normalized = row / scale
                remainder = normalized - (normalized @ self._basis.T) @ self._basis
                distance = float(np.linalg.norm(remainder) / np.linalg.norm(normalized))
            prefix_supported = prefix_supported and distance <= self._support_tolerance
            if radius is not None:
                radius = float(state_gain * radius
                               + fitted_error * np.linalg.norm(coordinates * self._inverse_singular)
                               + (0. if null_bound is None else null_bound * unseen))
            initial = row @ self._operator
            if not np.isfinite(initial).all() or (radius is not None and not np.isfinite(radius)):
                raise ValueError("rollout exceeded the supported numeric range")
            nominal.append(initial)
            supported.append(prefix_supported)
            distances.append(distance)
            radii.append(radius)
        nominal = np.stack(nominal)
        supported = np.array(supported)
        return {"prediction": np.where(supported[:, None], nominal, np.nan),
                "nominal": nominal, "supported_prefix": supported,
                "nominal_row_residual": np.array(distances), "error_radius": radii}


class ProgramAnchoredTransition(nn.Module):
    """Factor an endpoint into untreated baseline and treatment contrasts.

    Required configuration attributes are ``latent``, ``groups``, ``action_dim``,
    ``width``, and ``neighbors``. ``spatial_effect`` defaults to False. Enabling
    that option is an explicit request to train/use the spatial treatment branch;
    the caller must separately audit spatial endpoint evidence and checkpoint
    calibration. Static associations alone do not calibrate this branch.

    For program state ``m`` and action ``a``, the intrinsic response is
    ``e = m * tanh(g(a, context)) + b(a, context)`` followed by ``e + e @ H_self``.
    A separate action gate sends program responses through the fixed graph and
    ``H_neighbor``. Both are differenced against the *same protocol's* control
    action before aggregation. H_self is symmetric with zero diagonal;
    H_neighbor is symmetric. These are association operators, not causal edges.

    Input shapes: z [B,N,D], valid [B,N], action/null_action [B,A,action_dim],
    context [B,width]. Output node tensors are [B,N,D], population mean [B,D],
    and weights [B,N,N]. Invalid nodes may contain NaN and are excluded before
    every network and graph operation. Valid-node values must be finite.
    """

    _version = 3

    def __init__(self, c: Any):
        super().__init__()
        self.latent = int(c.latent)
        self.groups = int(c.groups)
        self.action_dim = int(c.action_dim)
        self.width = int(c.width)
        self.neighbors = int(c.neighbors)
        if not 0 < self.groups <= self.latent:
            raise ValueError("program groups must satisfy 0 < groups <= latent")
        if min(self.action_dim, self.width, self.neighbors) < 1:
            raise ValueError("positive action_dim, width and neighbors required")
        self.residual_dim = self.latent - self.groups

        scale = 0.03 / math.sqrt(self.groups)
        self.self_program = nn.Parameter(torch.randn(self.groups, self.groups) * scale)
        self.neighbor_program = nn.Parameter(torch.randn(self.groups, self.groups) * scale)
        self.program_bias = nn.Parameter(torch.zeros(self.groups))
        self.register_buffer("off_diagonal", 1.0 - torch.eye(self.groups))
        self.register_buffer(
            "spatial_effect_enabled", torch.tensor(bool(getattr(c, "spatial_effect", False)))
        )
        self.register_buffer(
            "anchored_coordinates", torch.tensor(bool(getattr(c, "anchor_programs", True)))
        )

        # Deterministic gates: dropout would break exact null-action cancellation
        # when response and reference are evaluated in the same training step.
        gate_dim = self.action_dim + self.width
        self.self_action = nn.Sequential(
            nn.Linear(gate_dim, self.width), nn.SiLU(),
            nn.Linear(self.width, 2 * self.groups),
        )
        self.neighbor_action = nn.Sequential(
            nn.Linear(gate_dim, self.width), nn.SiLU(),
            nn.Linear(self.width, 2 * self.groups),
        )

        if self.residual_dim:
            self.self_residual = nn.Sequential(
                nn.Linear(self.latent + gate_dim, self.width), nn.SiLU(),
                nn.Linear(self.width, self.width), nn.SiLU(),
                nn.Linear(self.width, self.residual_dim),
            )
            # Spatial residuals derive from the explicit program-message field.
            self.neighbor_residual = nn.Linear(
                self.groups, self.residual_dim, bias=False
            )
            self.drift_residual = nn.Sequential(
                nn.Linear(self.latent + self.width, self.width), nn.SiLU(),
                nn.Linear(self.width, self.residual_dim),
            )
            nn.init.zeros_(self.drift_residual[-1].weight)
            nn.init.zeros_(self.drift_residual[-1].bias)
        else:
            self.self_residual = None
            self.neighbor_residual = None
            self.drift_residual = None

        # Untreated endpoint drift is a separate mechanism. Initial identity is
        # merely initialization; pretreatment experiments must fit real controls.
        self.drift_program = nn.Parameter(torch.zeros(self.groups, self.groups))
        self.drift_context = nn.Linear(self.width, self.groups)
        nn.init.zeros_(self.drift_context.weight)
        nn.init.zeros_(self.drift_context.bias)
        # Five recorded protocol features condition the existing gates and baseline.
        self.protocol_weights = nn.Parameter(torch.zeros(5, self.width + self.latent))
        self.drift_source_clock = nn.Parameter(torch.zeros(self.width + self.latent))
        self._set_neighbor_effect_grad(bool(self.spatial_effect_enabled.item()))

    def _set_neighbor_effect_grad(self, enabled: bool) -> None:
        self.neighbor_action.requires_grad_(enabled)
        if self.neighbor_residual is not None:
            self.neighbor_residual.requires_grad_(enabled)
        # neighbor_program remains trainable for the *static* association loss.

    def set_spatial_effect(self, enabled: bool) -> None:
        """Switch the branch for explicitly audited spatial calibration.

        This method records only execution intent. It does not certify data
        support or calibration; those belong in the training checkpoint receipt.
        """
        if type(enabled) is not bool:
            raise ValueError("enabled must be bool")
        self.spatial_effect_enabled.fill_(enabled)
        self._set_neighbor_effect_grad(enabled)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args, **kwargs):
        key = prefix + "protocol_weights"
        if key not in state_dict and local_metadata.get("version", 1) < 2:
            # Legacy checkpoints stored only the single-endpoint parameters.
            state_dict = dict(state_dict)
            state_dict[key] = torch.zeros_like(self.protocol_weights)
        clock = prefix + "drift_source_clock"
        if clock not in state_dict and local_metadata.get("version", 1) < 3:
            state_dict = dict(state_dict)
            state_dict[clock] = torch.zeros_like(self.drift_source_clock)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args, **kwargs)
        self._set_neighbor_effect_grad(bool(self.spatial_effect_enabled.item()))

    def program_operators(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Effective, inspectable program operators; no directed-causal claim."""
        hs = 0.5 * (self.self_program + self.self_program.T) * self.off_diagonal
        hn = 0.5 * (self.neighbor_program + self.neighbor_program.T)
        return hs, hn

    @property
    def coordinate_kind(self) -> str:
        """Interpretation label for checkpoints, reports, and matched ablations."""
        return "fixed_program" if bool(self.anchored_coordinates.item()) else "unanchored"

    def _validate_state(self, z, valid):
        if z.ndim != 3 or z.shape[-1] != self.latent or not z.is_floating_point():
            raise ValueError("z must be floating [B,N,latent]")
        if valid.dtype != torch.bool or valid.shape != z.shape[:2]:
            raise ValueError("valid must be bool [B,N]")
        if z.shape[0] < 1 or z.shape[1] < 1 or not valid.any(1).all():
            raise ValueError("every source population must contain a valid node")
        if valid.device != z.device or not torch.isfinite(z[valid]).all():
            raise ValueError("finite valid-node states on one device required")
        return z.masked_fill(~valid[..., None], 0)

    def _action_summary(self, action, b, reference):
        if (
            action.ndim != 3 or action.shape[0] != b or action.shape[1] < 1
            or action.shape[-1] != self.action_dim
        ):
            raise ValueError("actions must be [B,A,action_dim] with A >= 1")
        if action.device != reference.device or not torch.isfinite(action).all():
            raise ValueError("finite action tokens on the state device required")
        # The upstream action encoder removes absent views; all received tokens
        # are semantic tokens, not unmasked padding.
        return action.to(reference.dtype).mean(1)

    def _protocol_terms(self, event, elapsed_hours, ref, source_time_hours):
        batch = ref.shape[0]
        if (not isinstance(event, torch.Tensor) or event.dtype not in (torch.int32, torch.int64)
                or event.shape != (batch,) or event.device != ref.device
                or ((event < 0) | (event > 3)).any()):
            raise ValueError("event must be integer [B] with natural/apply/continue/withdraw coded as 0/1/2/3")
        elapsed = ref.new_zeros(batch)
        known = ref.new_zeros(batch)
        if elapsed_hours is not None:
            if (not isinstance(elapsed_hours, torch.Tensor) or not elapsed_hours.is_floating_point()
                    or elapsed_hours.device != ref.device or elapsed_hours.shape != (batch,)
                    or not torch.isfinite(elapsed_hours).all() or (elapsed_hours < 0).any()):
                raise ValueError("elapsed_hours must be finite nonnegative floating [B], or None")
            elapsed = elapsed_hours.log1p().to(ref.dtype)
            known = torch.ones_like(elapsed)
        features = torch.stack((known, elapsed, event == 1, event == 2, event == 3), dim=-1)
        terms = features @ self.protocol_weights
        if source_time_hours is not None:
            if (not isinstance(source_time_hours, torch.Tensor) or not source_time_hours.is_floating_point()
                    or source_time_hours.device != ref.device or source_time_hours.shape != (batch,)
                    or torch.isinf(source_time_hours).any() or (source_time_hours < 0).any()):
                raise ValueError("source_time_hours must be nonnegative floating [B], with NaN for unknown origins")
            clock = (source_time_hours.nan_to_num()/24).log1p().to(terms.dtype)
            terms = terms + clock[:, None] * self.drift_source_clock.to(terms.dtype)
        return terms.split((self.width, self.latent), dim=-1)

    def _context(self, context, b, reference):
        if context is None:
            return reference.new_zeros(b, self.width)
        if context.shape != (b, self.width) or context.device != reference.device:
            raise ValueError("context must be [B,width] on the state device")
        if not torch.isfinite(context).all():
            raise ValueError("context must be finite")
        return context.to(reference.dtype)

    def _weights(self, coords, valid, coord_valid, spatial_mode, dtype):
        if spatial_mode not in ("real", "shuffle", "off"):
            raise ValueError("spatial_mode must be real, shuffle or off")
        if spatial_mode == "off":
            return torch.zeros(
                *valid.shape, valid.shape[1], device=valid.device, dtype=dtype
            )
        if spatial_mode == "shuffle" and coords is not None:
            cv = valid if coord_valid is None else coord_valid
            if cv.dtype != torch.bool or cv.shape != valid.shape or (cv & ~valid).any():
                raise ValueError("invalid coord_valid")
            coords = coords.clone()
            for i in range(len(valid)):
                ids = torch.where(cv[i])[0]
                order = torch.randperm(len(ids), device=coords.device)
                coords[i, ids] = coords[i, ids[order]]
        return spatial_weights(
            coords, valid, self.neighbors, coord_valid
        ).to(dtype=dtype)

    def _program_contrast(self, module, m, ac, reference_ac):
        gate, offset = module(ac).chunk(2, -1)
        gate0, offset0 = module(reference_ac).chunk(2, -1)
        return m * (gate.tanh() - gate0.tanh())[:, None] + (offset - offset0)[:, None]

    def _append_residual(self, programs, residual=None):
        if self.residual_dim == 0:
            return programs
        if residual is None:
            residual = programs.new_zeros(*programs.shape[:-1], self.residual_dim)
        return torch.cat((programs, residual), dim=-1)

    def forward(
        self, z, valid, action, null_action, coords=None, coord_valid=None,
        context=None, source_kind="contemporaneous_control", spatial_mode="real",
        *, elapsed_hours=None, event=None, source_time_hours=None,
    ):
        """Return an endpoint field and its exact additive decomposition.

        ``contemporaneous_control`` uses the measured control endpoint as its
        baseline. ``pretreatment`` permits learned untreated drift. Neither mode
        means that source nodes have matched target cells.
        """
        clean = self._validate_state(z, valid)
        b, n, _ = clean.shape
        if source_kind not in ("contemporaneous_control", "pretreatment"):
            raise ValueError("unknown source_kind")
        a = self._action_summary(action, b, clean)
        a0 = self._action_summary(null_action, b, clean)
        ctx = self._context(context, b, clean)
        protocol_drift = None
        if event is not None:
            protocol_context, protocol_drift = self._protocol_terms(event, elapsed_hours, clean, source_time_hours)
            ctx = ctx + protocol_context
        elif elapsed_hours is not None or source_time_hours is not None:
            raise ValueError("an event code is required when protocol times are supplied")
        ac = torch.cat((a, ctx), -1)
        reference_ac = torch.cat((a0, ctx), -1)
        m = clean[..., :self.groups]
        hs, hn = self.program_operators()
        weights = self._weights(coords, valid, coord_valid, spatial_mode, clean.dtype)

        drifted = clean
        if source_kind == "pretreatment" or event is not None:
            drift_m = m @ self.drift_program + self.drift_context(ctx)[:, None]
            drift_r = None
            if self.drift_residual is not None:
                drift_r = self.drift_residual(
                    torch.cat((clean, ctx[:, None].expand(-1, n, -1)), -1)
                )
            drifted = clean + self._append_residual(drift_m, drift_r)
            if protocol_drift is not None:
                drifted = drifted + protocol_drift[:, None]
        baseline = drifted if source_kind == "pretreatment" else clean
        baseline = baseline.masked_fill(~valid[..., None], 0)

        # With a recorded interval the same natural-transition parameters also
        # condition the treatment contrast. A contemporaneous vehicle remains
        # the exact baseline, irrespective of the estimated untreated drift.
        response_state = drifted if event is not None else clean
        m = response_state[..., :self.groups]
        direct = self._program_contrast(self.self_action, m, ac, reference_ac)
        self_program_effect = direct + direct @ hs
        self_r = None
        if self.self_residual is not None:
            joined = torch.cat((response_state, ac[:, None].expand(-1, n, -1)), -1)
            joined0 = torch.cat((response_state, reference_ac[:, None].expand(-1, n, -1)), -1)
            self_r = self.self_residual(joined) - self.self_residual(joined0)
        delta_self = self._append_residual(self_program_effect, self_r)
        delta_self = delta_self.masked_fill(~valid[..., None], 0)

        delta_neighbor = torch.zeros_like(clean)
        if bool(self.spatial_effect_enabled.item()) and bool(weights.any().item()):
            sender = self._program_contrast(self.neighbor_action, m, ac, reference_ac)
            sender = sender.masked_fill(~valid[..., None], 0)
            neighbor_m = (weights @ sender) @ hn
            neighbor_r = None
            if self.neighbor_residual is not None:
                neighbor_r = self.neighbor_residual(neighbor_m)
            delta_neighbor = self._append_residual(neighbor_m, neighbor_r)
            has_neighbors = weights.sum(-1) > 0
            delta_neighbor = delta_neighbor.masked_fill(~has_neighbors[..., None], 0)

        node_mean = (baseline + delta_self + delta_neighbor).masked_fill(~valid[..., None], 0)
        return {
            "baseline": baseline,
            "delta_self": delta_self,
            "delta_neighbor": delta_neighbor,
            "node_mean": node_mean,
            "mean": masked_mean(node_mean, valid),
            "weights": weights,
        }

    def predict_programs(
        self, values, visible, valid, coords=None, coord_valid=None, spatial_mode="real",
    ):
        """Static association prediction with hidden values removed everywhere.

        ``visible`` is [B,N,K], not just a node mask. Sender programs with missing
        or hidden values contribute neither values nor support. The graph is
        constructed from the complete observed source geometry before masking;
        it is never rewired using expression. Returns predictions and weights.
        """
        if values.ndim != 3 or values.shape[-1] != self.groups:
            raise ValueError("program values must be [B,N,groups]")
        if visible.shape != values.shape or visible.dtype != torch.bool:
            raise ValueError("visible must be bool and match program values")
        if valid.shape != values.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("valid must be bool [B,N]")
        if (visible & ~valid[..., None]).any():
            raise ValueError("padded nodes cannot have visible programs")
        if not torch.isfinite(values[visible]).all():
            raise ValueError("visible program values must be finite")
        w = self._weights(coords, valid, coord_valid, spatial_mode, values.dtype)
        masked = values.masked_fill(~visible, 0)
        support = w @ visible.to(values.dtype)
        neigh = (w @ masked) / support.clamp_min(1e-8)
        neigh = neigh.masked_fill(support <= 0, 0)
        hs, hn = self.program_operators()
        prediction = masked @ hs + neigh @ hn + self.program_bias
        return prediction.masked_fill(~valid[..., None], 0), w

    def structural_loss(
        self, program_values, program_mask, valid, coords=None, coord_valid=None,
        *, hide=None, mask_rate=0.35, spatial_mode="real",
    ):
        """Masked-program association loss; does not fit a future transition.

        Pass values in the same fixed program coordinates used by the state.
        Labels are used only after masking and only in the loss. Supplying
        ``hide`` is useful for deterministic evaluation and leakage checks.
        Returns (loss, scalar diagnostics).
        """
        if not bool(self.anchored_coordinates.item()):
            # In this capacity-matched ablation the first K latent axes are
            # learned. Fitting the shared operators to *fixed* program values
            # would assign two incompatible coordinate systems to one matrix.
            zero = (self.self_program.sum() + self.neighbor_program.sum()) * 0.0
            return zero, {"structural": zero, "structural_targets": zero.detach()}
        if program_values.ndim != 3 or program_values.shape[-1] != self.groups:
            raise ValueError("program_values must be [B,N,groups]")
        if program_mask.shape != program_values.shape or program_mask.dtype != torch.bool:
            raise ValueError("program_mask must be bool and match program_values")
        if valid.shape != program_values.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("valid must be bool [B,N]")
        observed = program_mask & valid[..., None]
        if not torch.isfinite(program_values[observed]).all():
            raise ValueError("measured program targets must be finite")
        if hide is None:
            if not 0 < mask_rate < 1:
                raise ValueError("mask_rate must be in (0, 1)")
            hide = torch.rand_like(program_values) < mask_rate
        elif hide.shape != program_values.shape or hide.dtype != torch.bool:
            raise ValueError("hide must be bool and match program_values")
        selected = hide & observed
        visible = observed & ~selected
        pred, _ = self.predict_programs(
            program_values, visible, valid, coords, coord_valid, spatial_mode
        )
        if selected.any():
            loss = (pred[selected] - program_values[selected].detach()).square().mean()
        else:
            # Preserve a valid zero-gradient path even for entirely absent panels.
            loss = pred.sum() * 0.0
        return loss, {
            "structural": loss,
            "structural_targets": selected.sum().to(program_values.dtype),
        }
