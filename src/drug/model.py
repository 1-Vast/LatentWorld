"""Drug task composition. State transition and generation belong to world/."""
import torch
from torch import nn
from .action import ActionEncoder


def reference_condition(condition):
    return {**condition, 'active': torch.zeros_like(condition['active']),
            'intensity': torch.zeros_like(condition['intensity'])}


class ConditionedExperiment(nn.Module):
    def __init__(self, world, action_config, source_kind='contemporaneous_control'):
        super().__init__()
        if world.config.action_dim != action_config.dim:
            raise ValueError('action width mismatch')
        self.world = world
        self.action_encoder = ActionEncoder(action_config)
        self.source_kind = source_kind

    def action(self, condition):
        return self.action_encoder(**condition)

    def reference(self, condition):
        return self.action(reference_condition(condition))

    def forward(self, source, condition, **kwargs):
        return self.world(source, self.action(condition), null_action=self.reference(condition),
                          source_kind=self.source_kind, **kwargs)
