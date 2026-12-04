"""Conditional branch supervision and an optional v4.1 transition residual."""
from itertools import combinations

import torch
from torch import nn

from src.world.model import LatentWorld
from src.world.transition import ProgramAnchoredTransition


def branch_losses(pred, target, protocol=None):
    """Masked MSEs and counts of observed scalar contrasts.

    Rows are distinct biological groups, columns are matched arm identities, and
    the last axis is the measured feature. NaN targets denote missing observations.
    Groups may enter an interaction only within the same protocol. Use separate
    calls for different arm menus or incomparable sampling times.
    """
    if pred.ndim != 3 or target.shape != pred.shape or not pred.is_floating_point():
        raise ValueError("expected prediction and target [groups, arms, features]")
    if not pred.isfinite().all() or target.isinf().any():
        raise ValueError("predictions must be finite; only NaN denotes missing targets")
    if protocol is None:
        protocol = torch.zeros(len(pred), dtype=torch.long, device=pred.device)
    if protocol.shape != (len(pred),) or protocol.dtype != torch.long or protocol.device != pred.device:
        raise ValueError("protocol must be an integer ID per group on the prediction device")
    visible = target.isfinite()
    residual = (pred - torch.nan_to_num(target.detach())).masked_fill(~visible, 0)
    zero = residual.sum() * 0
    sums = {"state": residual.square().sum(), "branch": zero, "interaction": zero}
    counts = {key: torch.zeros((), dtype=torch.long, device=pred.device) for key in sums}
    counts["state"] = visible.sum()
    for code in torch.unique(protocol):
        rows = protocol == code
        error, mask = residual[rows], visible[rows]
        for a, b in combinations(range(pred.shape[1]), 2):
            both = mask[:, a] & mask[:, b]
            delta = (error[:, a] - error[:, b]).masked_fill(~both, 0)
            n = both.sum(0)
            sums["branch"] = sums["branch"] + delta.square().sum()
            counts["branch"] = counts["branch"] + n.sum()
            center = delta.sum(0) / n.clamp_min(1)
            dev = (delta - center).masked_fill(~both, 0)
            # All unordered group-pair differences without a quadratic tensor.
            sums["interaction"] = sums["interaction"] + (n * dev.square().sum(0)).sum()
            counts["interaction"] = counts["interaction"] + (n * (n - 1) // 2).sum()
    return {k: sums[k] / counts[k].clamp_min(1) for k in sums}, counts


class ActionResidual(nn.Module):
    """Reference-subtracted by its caller; matches the historical factorial weights."""

    def __init__(self, config, operator, rank):
        super().__init__()
        if operator not in ("lowrank", "mlp") or type(rank) is not int or rank < 1:
            raise ValueError("choose lowrank or mlp and a positive integer rank")
        if operator == "mlp" and rank % 3:
            raise ValueError("exactly matched MLP width is 4*rank/3; MLP requires rank divisible by 3")
        groups = config.groups
        self.context = nn.Linear(config.action_dim + config.width, groups, bias=False)
        if operator == "lowrank":
            self.state = nn.Linear(groups, rank, bias=False)
            self.state_gate = nn.Linear(groups, rank, bias=False)
            self.action_gate = nn.Linear(groups, rank, bias=False)
            width = rank
        else:
            width = 4 * rank // 3
            self.joint = nn.Linear(2 * groups, width, bias=False)
        self.output = nn.Linear(width, groups, bias=False)
        nn.init.zeros_(self.output.weight)
        self.operator = operator

    def forward(self, m, c):
        k = self.context(c)[:, None]
        if self.operator == "lowrank":
            h = self.state(m) * torch.tanh(self.state_gate(m) + self.action_gate(k))
        else:
            h = torch.tanh(self.joint(torch.cat([m, k.expand_as(m)], dim=-1)))
        return self.output(h)


class ResearchTransition(ProgramAnchoredTransition):
    def __init__(self, config, operator, rank):
        super().__init__(config)
        self.extra = ActionResidual(config, operator, rank)

    def _program_contrast(self, module, m, ac, reference_ac):
        base = super()._program_contrast(module, m, ac, reference_ac)
        if module is self.self_action:
            base = base + (self.extra(m, ac) - self.extra(m, reference_ac))
        return base


def attach_operator(world, operator="native", rank=3):
    """Install on an initialized native world, retaining its fitted weights and placement."""
    old = world.transition
    if type(old) is not ProgramAnchoredTransition:
        raise ValueError("attach once to the native v4.1 transition")
    if operator != "native":
        transition = ResearchTransition(world.config, operator, rank).to(old.self_program)
        missing, unexpected = transition.load_state_dict(old.state_dict(), strict=False)
        if unexpected or set(missing) != {"extra." + k for k in transition.extra.state_dict()}:
            raise RuntimeError("v4.1 native transition fields changed")
        for name, parameter in old.named_parameters():
            transition.get_parameter(name).requires_grad_(parameter.requires_grad)
        transition.train(old.training)
        world.transition = transition
    return world


def build_world(config, operator="native", rank=3):
    """All variants start with identical native parameters for a fixed seed."""
    return attach_operator(LatentWorld(config), operator, rank)
