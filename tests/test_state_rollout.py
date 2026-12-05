import pytest
import torch

from src.world import LatentWorld, WorldConfig
from src.tasks.rna_prediction import decoded_rna_mean


@pytest.fixture
def sample():
    torch.manual_seed(43)
    config = WorldConfig.small(12, groups=4, latent=8, width=16, heads=2, action_dim=4, context_dim=2)
    world = LatentWorld(config).eval()
    valid = torch.tensor([[True, True, False], [True, True, True]])
    expr = torch.randn(2, 3, 12)
    source = {"x": expr, "valid": valid, "observed": valid[..., None].expand_as(expr),
              "context": torch.randn(2, 2), "context_mask": torch.ones(2, 2, dtype=torch.bool)}
    return world, source, torch.randn(2, 1, 4), torch.zeros(2, 1, 4)


def test_rna_readout_decodes_valid_cells_before_averaging(sample, monkeypatch):
    world, _, _, _ = sample
    monkeypatch.setattr(world, "decode", torch.square)
    z = torch.tensor([[[1.], [-3.], [7.]], [[2.], [5.], [-4.]]])
    state = {"z": z, "valid": torch.tensor([[True, True, False], [False, True, False]])}
    torch.testing.assert_close(decoded_rna_mean(world, state), torch.tensor([[5.], [25.]]))


def test_rollout_reuses_prediction_without_reencoding_or_target(sample):
    world, source, active, ref = sample
    start = world.initial_state(source)
    initial = start["z"].detach().clone()
    events = [torch.tensor([1, 1]), torch.tensor([3, 2])]
    hours = [torch.tensor([12., 12.]), torch.tensor([2., 6.])]
    with torch.no_grad():
        world.transition.protocol_weights[4, world.config.width:] = .3
    first = world.step(start, active, ref, elapsed_hours=hours[0], event=events[0])
    second = world.step(first, ref, ref, elapsed_hours=hours[1], event=events[1])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(world.encoder, "forward", lambda *args: pytest.fail("unexpected re-encoding"))
        path = world.rollout(start, [active, ref], [ref, ref], elapsed_hours=hours, events=events)
    torch.testing.assert_close(start["z"], initial)
    torch.testing.assert_close(path[1]["z"], second["z"])
    torch.testing.assert_close(second["z"][0, :2], first["z"][0, :2] + .3)
    torch.testing.assert_close(second["z"][1], first["z"][1])
    assert not second["z"][~start["valid"]].any()
    assert second["context"] is start["context"]
    assert not torch.allclose(world.state_mean(first), world.state_mean(start))
    with pytest.raises(ValueError, match="per step"):
        world.rollout(start, [active], [ref], elapsed_hours=[], events=events)


def test_step_and_endpoint_anchor_share_weights_and_gradients(sample):
    world, source, active, ref = sample
    state = world.initial_state(source)
    event, time = torch.tensor([1, 1]), torch.tensor([18., 24.])
    recorded = dict(source, event=event, elapsed_hours=time)
    with torch.no_grad():
        world.transition.protocol_weights[1].fill_(.04)
        world.transition.drift_program.fill_(.15)
    for kind in ("pretreatment", "contemporaneous_control"):
        pred = world.step(state, active, ref, event=event, elapsed_hours=time, source_kind=kind)
        anchor, _ = world.condition_on(recorded, active, ref, source_kind=kind)
        torch.testing.assert_close(world.state_mean(pred), anchor)
    # Explicit protocol gates make inherited natural dynamics observable to an
    # active contrast even when both treatment and reference use the same source.
    world.state_mean(pred).sum().backward()
    assert world.transition.drift_program.grad.abs().sum() > 0
    assert world.transition.protocol_weights.grad.abs().sum() > 0
    ctrl = world.step(state, ref, ref, event=event, elapsed_hours=time, source_kind="contemporaneous_control")
    torch.testing.assert_close(ctrl["z"], state["z"], atol=0, rtol=0)


def test_only_initial_source_can_be_a_contemporaneous_proxy(sample):
    world, source, _, ref = sample
    state = world.initial_state(source)
    events = [torch.zeros(2, dtype=torch.long)] * 2
    hours = [torch.full((2,), 12.)] * 2
    with torch.no_grad():
        world.transition.protocol_weights[0, world.config.width:] = .3
    first, second = world.rollout(state, [ref, ref], [ref, ref], elapsed_hours=hours,
                                  events=events, source_kind="contemporaneous_control")
    torch.testing.assert_close(first["z"], state["z"], atol=0, rtol=0)
    valid = state["valid"]
    torch.testing.assert_close(second["z"][valid], first["z"][valid] + .3)


def test_legacy_checkpoints_and_missing_duration(sample):
    world, source, active, ref = sample
    expected = world.condition_on(source, active, ref)[0]
    key = "transition.protocol_weights"
    old = {k: v.clone() for k, v in world.state_dict().items() if k != key}
    world.transition.protocol_weights.data.fill_(21.)
    assert torch.equal(expected, world.condition_on(source, active, ref)[0])
    world.load_state_dict(old, strict=True)
    assert not world.transition.protocol_weights.detach().any()
    assert torch.equal(expected, world.condition_on(source, active, ref)[0])
    state = world.initial_state(source)
    natural = torch.zeros(2, dtype=torch.int64)
    with torch.no_grad():
        world.transition.protocol_weights[0, world.config.width:] = 1.
    unknown = world.step(state, ref, ref, elapsed_hours=None, event=natural)
    measured = world.step(state, ref, ref, elapsed_hours=torch.zeros(2), event=natural)
    assert torch.allclose(measured["z"][state["valid"]], unknown["z"][state["valid"]] + 1.)
    del old["transition.drift_program"]
    with pytest.raises(RuntimeError, match="drift_program"):
        world.load_state_dict(old, strict=True)
    for bad_time in (torch.tensor([-1., 0.]), torch.tensor([float("nan"), 0.])):
        with pytest.raises(ValueError, match="elapsed_hours"):
            world.step(state, active, ref, elapsed_hours=bad_time, event=natural)
    with pytest.raises(ValueError, match="event"):
        world.step(state, active, ref, elapsed_hours=None, event=torch.tensor([0, 4]))
