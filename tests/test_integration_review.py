"""Regression for a missing-program supervision bug found in independent review."""
import pytest
import torch

from src.world.config import WorldConfig
from src.world.model import LatentWorld
from src.world.objectives import endpoint_loss, spatial_endpoint_loss, require_endpoint_program_support


def test_missing_program_cannot_be_supervised_as_a_zero_endpoint():
    config = WorldConfig.small(4, groups=2, latent=4, width=16, heads=4,
                              action_dim=4, encoder_depth=1, context_depth=1,
                              flow_depth=1, decoder_depth=1, slots=2)
    model = LatentWorld(config)
    model.calibrated.fill_(True)
    # Computational programs are genes [0,1] and [2,3]. Program 1 is entirely
    # absent, not a zero-valued observed target. The previous mean loss imposed
    # dL/d(anchor[1])=0.5 at anchor[1]=1 despite no observation of that program.
    expression = torch.tensor([[[1., 2., 0., 0.], [3., 4., 0., 0.]]])
    observed = torch.tensor([[[True, True, False, False]]]).expand_as(expression)
    cloud = {"x": expression, "observed": observed,
             "valid": torch.ones(1, 2, dtype=torch.bool),
             "coords": torch.tensor([[[0., 0.], [1., 0.]]]),
             "coord_valid": torch.ones(1, 2, dtype=torch.bool)}
    _, program_mask, _ = model.encoder.programs(expression, observed)
    assert program_mask[0, 0].tolist() == [True, False]
    action = torch.zeros(1, 1, config.action_dim)
    with pytest.raises(ValueError, match="completely unobserved program"):
        endpoint_loss(model, cloud, cloud, action, expression_weight=0.)
    with pytest.raises(ValueError, match="completely unobserved program"):
        spatial_endpoint_loss(model, cloud, cloud, action, action)
    # A partially covered program remains an explicitly measured-subset statistic.
    partial = {**cloud, "observed": observed.clone()}
    partial["observed"][..., 2] = True
    require_endpoint_program_support(model, partial, partial)
