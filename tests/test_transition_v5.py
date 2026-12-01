"""Mechanism tests, not biological-effect or causal validation."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.world import AffinePopulationTransition
from src.world.transition import ProgramAnchoredTransition


def configuration(spatial=False, residual=True):
    return SimpleNamespace(
        latent=10 if residual else 4, groups=4, action_dim=6,
        width=16, neighbors=2, spatial_effect=spatial,
    )


def fixture(spatial=True):
    torch.manual_seed(23)
    model = ProgramAnchoredTransition(configuration(spatial))
    z = torch.randn(2, 5, 10)
    valid = torch.tensor([[True, True, True, True, True], [True, True, True, False, False]])
    coords = torch.randn(2, 5, 2)
    action = torch.randn(2, 2, 6)
    null = torch.randn(2, 1, 6)
    context = torch.randn(2, 16)
    return model, z, valid, coords, action, null, context


def test_control_contrast_is_exact_zero_even_in_training_mode():
    model, z, valid, coords, action, _, context = fixture()
    model.train()
    result = model(z, valid, action, action, coords=coords, context=context)
    assert torch.equal(result["delta_self"], torch.zeros_like(z))
    assert torch.equal(result["delta_neighbor"], torch.zeros_like(z))
    assert torch.equal(result["node_mean"], z.masked_fill(~valid[..., None], 0))


def test_permutation_equivariance_and_population_invariance():
    model, z, valid, coords, action, null, context = fixture()
    out = model(z, valid, action, null, coords=coords, context=context)
    p = torch.tensor([2, 4, 0, 3, 1])
    swapped = model(z[:, p], valid[:, p], action, null, coords=coords[:, p], context=context)
    for key in ("baseline", "delta_self", "delta_neighbor", "node_mean"):
        torch.testing.assert_close(swapped[key], out[key][:, p], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(swapped["mean"], out["mean"], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(swapped["weights"], out["weights"][:, p][:, :, p])


def test_missing_coordinates_or_disabled_branch_are_exact_zero():
    model, z, valid, coords, action, null, _ = fixture()
    without = model(z, valid, action, null)
    assert torch.equal(without["delta_neighbor"], torch.zeros_like(z))
    assert torch.count_nonzero(without["weights"]) == 0
    off = model(z, valid, action, null, coords=coords, spatial_mode="off")
    assert torch.count_nonzero(off["delta_neighbor"]) == 0
    model.set_spatial_effect(False)
    disabled = model(z, valid, action, null, coords=coords)
    assert torch.count_nonzero(disabled["delta_neighbor"]) == 0
    assert not any(p.requires_grad for p in model.neighbor_action.parameters())
    assert model.neighbor_program.requires_grad  # still statically trainable


def test_padding_nan_never_enters_state_or_graph_operations():
    model, z, valid, coords, action, null, context = fixture()
    expected = model(z, valid, action, null, coords=coords, context=context)
    z = z.masked_fill(~valid[..., None], float("nan"))
    coords = coords.masked_fill(~valid[..., None], float("nan"))
    actual = model(z, valid, action, null, coords=coords, context=context)
    for key in expected:
        assert torch.isfinite(actual[key]).all()
        torch.testing.assert_close(actual[key], expected[key])
    assert torch.count_nonzero(actual["node_mean"][~valid]) == 0
    z[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite valid-node"):
        model(z, valid, action, null, coords=coords)


def test_neural_residual_cannot_rewrite_program_coordinates():
    model, z, valid, coords, action, null, context = fixture()
    before = model(z, valid, action, null, coords=coords, context=context)
    with torch.no_grad():
        for p in model.self_residual.parameters():
            p.add_(torch.randn_like(p))
        for p in model.neighbor_residual.parameters():
            p.add_(torch.randn_like(p))
    after = model(z, valid, action, null, coords=coords, context=context)
    torch.testing.assert_close(after["node_mean"][..., :4], before["node_mean"][..., :4], rtol=0, atol=0)
    assert not torch.allclose(after["node_mean"][..., 4:], before["node_mean"][..., 4:])


def test_pretreatment_control_can_learn_drift_without_treatment_effect():
    model, z, valid, coords, action, _, context = fixture()
    with torch.no_grad():
        model.drift_context.bias.fill_(0.5)
    contemporary = model(z, valid, action, action, coords=coords, context=context)
    pretreatment = model(
        z, valid, action, action, coords=coords, context=context, source_kind="pretreatment"
    )
    assert torch.count_nonzero(pretreatment["delta_self"]) == 0
    assert torch.count_nonzero(pretreatment["delta_neighbor"]) == 0
    torch.testing.assert_close(
        pretreatment["baseline"][valid][:, :4], contemporary["baseline"][valid][:, :4] + 0.5
    )


def test_action_and_state_gradient_paths_are_live_and_masked():
    model, z, valid, coords, action, null, context = fixture()
    z.requires_grad_()
    action.requires_grad_()
    out = model(z, valid, action, null, coords=coords, context=context)
    loss = out["node_mean"][valid].square().mean()
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert torch.count_nonzero(z.grad[~valid]) == 0
    assert action.grad is not None and action.grad.abs().sum() > 0
    assert model.self_program.grad is not None and model.self_program.grad.abs().sum() > 0
    assert model.neighbor_program.grad is not None and model.neighbor_program.grad.abs().sum() > 0
    assert model.self_action[0].weight.grad.abs().sum() > 0
    assert model.neighbor_action[0].weight.grad.abs().sum() > 0


def test_static_prediction_cannot_access_any_hidden_program_value():
    model, z, valid, coords, _, _, _ = fixture()
    values = z[..., :4].clone()
    visible = valid[..., None].expand_as(values).clone()
    visible[:, 1, :2] = False
    visible[:, 2, 2:] = False
    before, _ = model.predict_programs(values, visible, valid, coords)
    corrupted = values.masked_fill(~visible, float("nan"))
    after, _ = model.predict_programs(corrupted, visible, valid, coords)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    hs, hn = model.program_operators()
    torch.testing.assert_close(hs, hs.T, rtol=0, atol=0)
    torch.testing.assert_close(hn, hn.T, rtol=0, atol=0)
    assert torch.count_nonzero(hs.diag()) == 0


def test_structural_objective_trains_both_static_operators_with_effect_disabled():
    model, z, valid, coords, _, _, _ = fixture(spatial=False)
    values = z[..., :4].clone()
    measured = valid[..., None].expand_as(values).clone()
    hide = torch.zeros_like(measured)
    hide[:, 0, 0] = True
    hide[:, 1, 1] = True
    loss, stats = model.structural_loss(values, measured, valid, coords, hide=hide)
    assert stats["structural_targets"] == 4
    loss.backward()
    assert model.self_program.grad.abs().sum() > 0
    assert model.neighbor_program.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.neighbor_action.parameters())


def test_state_dict_restores_disabled_branch_and_gradient_flags():
    enabled = ProgramAnchoredTransition(configuration(spatial=True))
    disabled = ProgramAnchoredTransition(configuration(spatial=False))
    enabled.load_state_dict(disabled.state_dict())
    assert not bool(enabled.spatial_effect_enabled.item())
    assert not any(p.requires_grad for p in enabled.neighbor_action.parameters())


def test_no_residual_dimensions_and_empty_structural_support():
    model = ProgramAnchoredTransition(configuration(spatial=False, residual=False))
    z = torch.randn(1, 2, 4)
    valid = torch.ones(1, 2, dtype=torch.bool)
    a = torch.randn(1, 1, 6)
    result = model(z, valid, a, a, source_kind="pretreatment")
    torch.testing.assert_close(result["node_mean"], z)
    empty = torch.zeros_like(z, dtype=torch.bool)
    loss, stats = model.structural_loss(z * float("nan"), empty, valid)
    assert loss == 0 and stats["structural_targets"] == 0
    loss.backward()


def test_rejects_unknown_semantics_and_invalid_dimensions():
    model, z, valid, coords, action, null, _ = fixture()
    with pytest.raises(ValueError, match="source_kind"):
        model(z, valid, action, null, source_kind="pseudo_time")
    with pytest.raises(ValueError, match="spatial_mode"):
        model(z, valid, action, null, coords=coords, spatial_mode="expression_knn")
    c = configuration()
    c.groups = c.latent + 1
    with pytest.raises(ValueError, match="groups"):
        ProgramAnchoredTransition(c)


def test_unanchored_ablation_does_not_fit_program_supervision_in_other_coordinates():
    c = configuration()
    c.anchor_programs = False
    model = ProgramAnchoredTransition(c)
    values = torch.randn(1, 3, c.groups)
    measured = torch.ones_like(values, dtype=torch.bool)
    valid = torch.ones(1, 3, dtype=torch.bool)
    loss, stats = model.structural_loss(values, measured, valid)
    assert model.coordinate_kind == "unanchored"
    assert loss == 0 and stats["structural_targets"] == 0
    loss.backward()
    assert torch.count_nonzero(model.self_program.grad) == 0


def test_affine_rollout_supports_contrast_after_absolute_trajectory_diverges():
    x = np.array([[0., 0.], [1., 0.], [0., 0.]])
    a = np.array([[0.], [0.], [1.]])
    y = np.array([[0., 1.], [.5, 1.], [2., 1.]])
    model = AffinePopulationTransition(x, a, y)
    actions = [[1.], [0.], [0.]]
    absolute = model.rollout([0., 0.], actions, null_bound=1.)
    effect = model.rollout([0., 0.], actions, reference_initial=[0., 0.],
                           reference_actions=np.zeros((3, 1)))
    np.testing.assert_array_equal(absolute['supported_prefix'], [True, False, False])
    assert np.isnan(absolute['prediction'][1:]).all()
    assert absolute['error_radius'][1] >= 1
    np.testing.assert_allclose(effect['prediction'], [[2., 0.], [1., 0.], [.5, 0.]], atol=1e-12)
    assert effect['error_radius'] == [None] * 3
    with pytest.raises(ValueError, match='provide both'):
        model.rollout([0., 0.], actions, reference_initial=[0., 0.])


def test_affine_rollout_does_not_use_rank_cutoff_as_support_tolerance():
    transition = AffinePopulationTransition([[0., 0.], [1., 0.]], np.empty((2, 0)),
                                            [[0., 0.], [1., 0.]], rtol=1e-2)
    query = transition.rollout([1., 1e-4], np.empty((2, 0)))
    np.testing.assert_array_equal(query['supported_prefix'], [False, False])
    assert query['nominal_row_residual'][1] < 1e-12
