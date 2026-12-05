"""Behavioral checks for fixed coordinates, masking, fusion, and decoding."""
from dataclasses import replace
import pytest
import torch
from src.world.config import WorldConfig
from src.world.encoder import ProgramProjector
from src.world.encoder import GeneEncoder, PopulationEncoder
from src.tasks.rna_prediction import RepresentationDecoder, LatentFlow


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(2)
    torch.manual_seed(29)


def test_signed_overlap_and_coverage_are_observed_quantities():
    matrix = torch.tensor([[1., 1.], [-1., 0.], [0., 2.], [0., -1.]])
    projector = ProgramProjector(matrix)
    x = torch.tensor([[[2., 4., float('nan'), 10.], [1., 2., 3., 4.]]], requires_grad=True)
    observed = torch.tensor([[[True, True, False, True], [False, False, False, False]]])
    values, mask, coverage = projector(x, observed)
    torch.testing.assert_close(values, torch.tensor([[[-1., -4.], [0., 0.]]]))
    torch.testing.assert_close(coverage, torch.tensor([[[1., .5], [0., 0.]]]))
    assert mask.tolist() == [[[True, True], [False, False]]]
    values.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[~observed].abs().sum() == 0
    assert not projector.matrix.requires_grad and len(list(projector.parameters())) == 0


def test_program_gene_permutation_and_missing_value_invariance():
    matrix = torch.tensor([[1., 1.], [-1., 0.], [0., 2.], [0., -1.]])
    x = torch.randn(2, 3, 4)
    observed = torch.rand(2, 3, 4) > .3
    projector = ProgramProjector(matrix)
    expected = projector(x, observed)
    ids = torch.tensor([2, 0, 3, 1])
    actual = ProgramProjector(matrix[ids])(x[..., ids], observed[..., ids])
    poison = projector(x.masked_fill(~observed, float('nan')), observed)
    for a, b, c in zip(expected, actual, poison):
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a, c)


def test_anchor_prefix_is_fixed_and_masked_genes_never_leak_via_overlap():
    c = WorldConfig.small(6, groups=3, latent=10, width=32)
    group = torch.tensor([0, 0, 1, 1, 2, 2])
    matrix = torch.tensor([[1., 1., 0.], [-1., 0., 1.], [1., 2., 0.],
                           [0., -1., 1.], [0., 1., 1.], [1., 0., -1.]])
    model = GeneEncoder(c, group, matrix).eval()
    x = torch.randn(2, 4, 6, requires_grad=True)
    observed = torch.ones_like(x, dtype=torch.bool)
    hide = torch.zeros(2, 4, 3, dtype=torch.bool)
    hide[:, 1, 1] = True
    hidden_genes = hide[..., group]
    z, tokens = model(x, observed, hide)
    poison = x.detach().masked_fill(hidden_genes, float('nan'))
    alt_z, alt_tokens = model(poison, observed, hide)
    torch.testing.assert_close(z, alt_z)
    torch.testing.assert_close(tokens, alt_tokens)
    anchors, _, _ = model.programs(x, observed & ~hidden_genes)
    torch.testing.assert_close(z[..., :c.groups], anchors)
    z.square().sum().backward()
    assert x.grad[hidden_genes].abs().sum() == 0
    assert x.grad[~hidden_genes].abs().sum() > 0
    assert z.shape == (2, 4, c.latent) and tokens.shape == (2, 4, c.groups, c.width)


def test_cell_permutation_and_all_missing_rna_are_finite():
    c = WorldConfig.small(6)
    model = GeneEncoder(c).eval()
    x = torch.randn(2, 4, 6)
    observed = torch.rand(2, 4, 6) > .3
    observed[:, 2] = False
    x = x.masked_fill(~observed, float('nan'))
    ids = torch.tensor([3, 0, 2, 1])
    z, tokens = model(x, observed)
    permuted_z, permuted_tokens = model(x[:, ids], observed[:, ids])
    torch.testing.assert_close(z[:, ids], permuted_z)
    torch.testing.assert_close(tokens[:, ids], permuted_tokens)
    assert torch.isfinite(z).all() and not z[:, 2, :c.groups].any()


def test_optional_missing_views_equal_absent_views_even_with_nan():
    c = WorldConfig.small(8, paired_dim=3, context_dim=2, modality_dropout=0.0)
    model = PopulationEncoder(c).eval()
    z = torch.randn(2, 5, c.latent)
    valid = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])
    z[~valid] = float('nan')
    baseline = model(z, valid)
    alternative = model(z, valid, paired=torch.full((2, 5, 3), float('nan')),
                        paired_mask=torch.zeros(2, 5, 3, dtype=torch.bool),
                        context=torch.full((2, 2), float('nan')),
                        context_mask=torch.zeros(2, 2, dtype=torch.bool))
    for a, b in zip(baseline, alternative):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not alternative[1][~valid].any()


def test_observed_optional_views_have_gradients_and_permutation_equivariance():
    c = WorldConfig.small(8, paired_dim=3, context_dim=2, modality_dropout=0.0)
    model = PopulationEncoder(c).eval()
    z = torch.randn(2, 5, c.latent, requires_grad=True)
    valid = torch.ones(2, 5, dtype=torch.bool)
    pair = torch.randn(2, 5, 3, requires_grad=True)
    ctx = torch.randn(2, 2, requires_grad=True)
    pm = torch.ones_like(pair, dtype=torch.bool)
    cm = torch.ones_like(ctx, dtype=torch.bool)
    slots, cells = model(z, valid, paired=pair, paired_mask=pm, context=ctx, context_mask=cm)
    ids = torch.tensor([2, 0, 4, 1, 3])
    ps, pc = model(z[:, ids], valid[:, ids], paired=pair[:, ids], paired_mask=pm[:, ids], context=ctx, context_mask=cm)
    torch.testing.assert_close(slots, ps, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(cells[:, ids], pc, atol=1e-6, rtol=1e-5)
    slots.square().sum().backward()
    assert pair.grad.abs().sum() > 0 and ctx.grad.abs().sum() > 0
    assert z.grad.abs().sum() > 0


def test_decoder_noise_is_explicit_and_disabled_in_eval():
    c = WorldConfig.small(10)
    decoder = RepresentationDecoder(c)
    z = torch.randn(2, 5, c.latent, requires_grad=True)
    ordinary = decoder(z)
    torch.testing.assert_close(ordinary, decoder(z), rtol=0, atol=0)
    assert not torch.equal(ordinary, decoder(z, noise_std=c.latent_noise))
    decoder.eval()
    torch.testing.assert_close(decoder(z), decoder(z, noise_std=1.0), rtol=0, atol=0)
    ordinary.square().mean().backward()
    assert z.grad.abs().sum() > 0 and ordinary.shape == (2, 5, c.genes)


def test_flow_keeps_sample_queries_independent_and_memory_connected():
    c = WorldConfig.small(10)
    model = LatentFlow(c).eval()
    memory = torch.randn(2, 4, c.width, requires_grad=True)
    noise = torch.randn(2, 5, c.latent)
    z = model.sample(memory, 5, steps=2, noise=noise)
    ids = torch.tensor([4, 1, 0, 3, 2])
    alternative = model.sample(memory, 5, steps=2, noise=noise[:, ids])
    torch.testing.assert_close(z[:, ids], alternative, atol=1e-6, rtol=1e-5)
    z.square().mean().backward()
    assert z.shape == noise.shape and torch.isfinite(z).all()
    assert memory.grad.abs().sum() > 0
    assert model.output[1].weight.grad.abs().sum() > 0


def test_configuration_and_program_contracts_fail_early():
    with pytest.raises(ValueError, match='latent must exceed'):
        WorldConfig.small(12, groups=8, latent=8)
    with pytest.raises(ValueError, match='anchor_programs'):
        WorldConfig.small(12, anchor_programs=1)
    with pytest.raises(ValueError, match='latent_noise'):
        WorldConfig.small(12, latent_noise=float('nan'))
    with pytest.raises(ValueError, match='nonempty programs'):
        ProgramProjector(torch.zeros(5, 2))
    with pytest.raises(ValueError, match='positive integer'):
        LatentFlow(WorldConfig.small(12)).sample(torch.randn(1, 4, 64), True)
    assert WorldConfig.base(100).width == 384 and WorldConfig.large(100).latent == 256
    ablated = GeneEncoder(replace(WorldConfig.small(6), anchor_programs=False))
    assert ablated(torch.randn(1, 2, 6), torch.ones(1, 2, 6, dtype=torch.bool))[0].shape[-1] == 24
