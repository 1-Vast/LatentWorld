import pytest
import torch

from src.world.paired import PairedPopulationTransition


def controller(tmp_path, seed=3):
    gen = torch.Generator().manual_seed(seed)
    weights = [{k: torch.randn(*shape, generator=gen) * .1 for k, shape in
                {"0.weight": (16, 10), "0.bias": (16,), "2.weight": (3, 16), "2.bias": (3,)}.items()}
               for _ in range(3)]
    path = tmp_path / f"controller_{seed}.pt"
    torch.save(dict(format="lcwm.paired.population.v1", seeds=[61, 419, 2053], weights=weights), path)
    return PairedPopulationTransition.load(path)


@pytest.mark.parametrize("n,width", [(9, 1), (7, 4), (5, 60)])
def test_saved_cut_and_two_suffixes(tmp_path, n, width):
    model = controller(tmp_path)
    schema = dict(feature_names=[f"c{i}" for i in range(width)])
    x, y, a, b = torch.randn(4, n, width, generator=torch.Generator().manual_seed(5))
    first = model.fit_edge(x, y, elapsed_hours=24., **schema)
    query = x[:2] + .5
    state = model.initial_state(query, first, **schema)
    torch.testing.assert_close(model.readout(state), query.double())
    cut = model.step(state, first)
    saved = tmp_path / "cut.pt"
    torch.save(cut, saved)
    reloaded = torch.load(saved, weights_only=True)
    edges = [model.fit_edge(y, target, elapsed_hours=1., **schema) for target in (a, b)]
    pred = [model.step(cut, edge) for edge in edges]
    for old, edge in reversed(list(zip(pred, edges))):
        resumed = model.step(reloaded, edge)
        for key in ("visible", "history"):
            torch.testing.assert_close(resumed[key], old[key], rtol=0, atol=0)
            torch.testing.assert_close(cut[key], reloaded[key], rtol=0, atol=0)
        before = sum(cut[k].square().sum(2) for k in ("visible", "history"))
        after = sum(resumed[k].square().sum(2) for k in ("visible", "history"))
        assert (after <= before + 1e-10).all()
    assert not torch.allclose(model.readout(pred[0]), model.readout(pred[1]))
    obs = y[:2]
    refresh = model.observe(cut, obs, **schema)
    reset = model.observe(cut, obs, reset=True, **schema)
    for seen in (refresh, reset):
        torch.testing.assert_close(model.readout(seen), obs.double())
    assert not reset["history"].any()
    torch.testing.assert_close(refresh["history"], cut["history"])
    with pytest.raises(ValueError, match="rows"):
        model.observe(cut, obs[:1], **schema)


def test_disjoint_support_requires_common_reference(tmp_path):
    model = controller(tmp_path)
    x, y, u, z = torch.randn(4, 5, 3, generator=torch.Generator().manual_seed(29))
    schema = dict(feature_names=["a", "b", "c"])
    ref = torch.cat([y, u])
    first = model.fit_edge(x, y, elapsed_hours=1., target_reference=ref, **schema)
    cut = model.step(model.initial_state(x, first, **schema), first)
    second = model.fit_edge(u, z, elapsed_hours=1., source_reference=ref, **schema)
    assert model.readout(model.step(cut, second)).shape == x.shape
    with pytest.raises(ValueError, match="cut reference"):
        model.step(cut, model.fit_edge(u, z, elapsed_hours=1., **schema))
    with pytest.raises(ValueError, match="order"):
        model.initial_state(x, first, feature_names=["b", "a", "c"])
    with pytest.raises(ValueError, match="model"):
        controller(tmp_path, 4).step(cut, second)


def test_invalid_support_and_zero_spread(tmp_path):
    model = controller(tmp_path)
    x = torch.ones(5, 3)
    schema = dict(feature_names=["a", "b", "c"])
    edge = model.fit_edge(x, x * 2, elapsed_hours=2., **schema)
    pred = model.step(model.initial_state(x, edge, **schema), edge)
    torch.testing.assert_close(model.readout(pred), 2 * x.double())
    for a, b, t in [(x, x[:-1], 2.), (x[:1], x[:1], 1.), (x, x, 0.), (x, x, float("nan")),
                    (x, x * torch.nan, 1.)]:
        with pytest.raises(ValueError):
            model.fit_edge(a, b, elapsed_hours=t, **schema)
    with pytest.raises(ValueError):
        model.fit_edge(x, x, elapsed_hours=2., feature_names=["a", "a", "c"])
    bad = tmp_path / "bad.pt"
    torch.save({"format": "wrong"}, bad)
    with pytest.raises(ValueError, match="checkpoint"):
        PairedPopulationTransition.load(bad)
