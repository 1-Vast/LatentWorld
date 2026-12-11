"""R1 interface equivalence and R2 finite-support population counterexamples."""
from dataclasses import replace
import json
from pathlib import Path

import torch

from reusable import PopulationState, ReusableWorld
from src.world import LatentWorld, WorldConfig


def maxdiff(left, right):
    return float((left - right).abs().max().detach())


def fixture():
    config = WorldConfig.small(8, groups=3, latent=6, width=16, heads=2, slots=2,
                               encoder_depth=1, flow_depth=1, decoder_depth=1,
                               action_dim=4, paired_dim=2, context_dim=3,
                               neighbors=2, spatial_effect=True)
    base = LatentWorld(config).double().eval()
    with torch.no_grad():
        base.latent_mean.copy_(torch.linspace(-0.6, 0.4, config.latent))
        base.latent_std.copy_(torch.linspace(0.5, 1.8, config.latent))
        base.calibrated.fill_(True)
        base.transition.drift_program.fill_diagonal_(0.15)
        base.transition.drift_residual[-1].bias.fill_(0.15)
    valid = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])
    x = torch.randn(2, 5, config.genes)
    observed = valid[..., None].expand_as(x).clone()
    observed[:, 1, 2] = False
    paired_mask = valid[..., None].expand(2, 5, 2).clone()
    paired_mask[:, 1, 0] = False
    coord_valid = valid.clone()
    coord_valid[:, 2] = False
    context_mask = torch.tensor([[True, False, True], [True, True, True]])
    source = dict(x=x.masked_fill(~observed, float("nan")).requires_grad_(),
                  observed=observed, valid=valid,
                  paired=torch.randn(2, 5, 2).masked_fill(~paired_mask, float("nan")),
                  paired_mask=paired_mask, coords=torch.randn(2, 5, 2),
                  coord_valid=coord_valid, context=torch.randn(2, 3),
                  context_mask=context_mask)
    return base, source


def interface():
    base, source = fixture()
    config = base.config
    a1, a2, reference = (torch.randn(2, 2, config.action_dim).requires_grad_() for _ in range(3))
    noise1, noise2 = (torch.randn(2, 7, config.latent) for _ in range(2))
    context = dict(context=source["context"], context_mask=source["context_mask"])
    common = dict(reference=reference, n=7, steps=2, **context)
    same_seed = {}
    for centered, count in ((True, 7), (True, 1), (False, 7)):
        cfg = replace(config, center_samples=centered)
        production = LatentWorld(cfg).double().eval()
        world = ReusableWorld(cfg).double().eval()
        production.load_state_dict(base.state_dict(), strict=True)
        world.load_state_dict(base.state_dict(), strict=True)
        noise = noise1[:, :count]
        expected = production(source, a1, null_action=reference, source_kind="pretreatment",
                              n=count, steps=2, noise=noise)
        initial = world.observe(source)
        assert set(initial.measured_views) == {"coords", "coord_valid", "paired", "paired_mask"}
        assert all(initial.measured_views[k] is source[k] for k in initial.measured_views)
        first = world.step(initial, a1, **{**common, "n": count}, noise=noise)
        assert not first.measured_views and bool(first.valid.all())
        raw = expected["latent"] * production.latent_std + production.latent_mean
        observed_error = maxdiff(initial.raw, production.encode(source))
        raw_error = maxdiff(first.raw, raw)
        expression_error = maxdiff(world.readout(first), expected["expression"])
        assert max(observed_error, raw_error, expression_error) < 1e-12
        same_seed[f"center_{centered}_n_{count}"] = {
            "observed_raw_maxdiff": observed_error, "predicted_raw_maxdiff": raw_error,
            "expression_maxdiff": expression_error}

    world = ReusableWorld(config).double().eval()
    world.load_state_dict(base.state_dict(), strict=True)
    initial = world.observe(source)
    first = world.step(initial, a1, **common, noise=noise1)
    context2 = {**common, "context": -source["context"]}
    second = world.step(first, a2, **context2, noise=noise2)
    assert not second.measured_views and bool(second.valid.all())
    second_readout = world.readout(second)
    gradients = torch.autograd.grad(second_readout.square().mean(),
                                    (source["x"], first.raw, a1, a2, world.flow.output[-1].weight))
    grad_norm = dict(zip(("initial_RNA", "predicted_intermediate", "action_1", "action_2",
                          "shared_flow_weight"), (float(g.norm()) for g in gradients)))
    assert all(torch.isfinite(g).all() for g in gradients) and min(grad_norm.values()) > 1e-8
    assert float(gradients[0][~source["observed"]].abs().max()) == 0.0
    assert bool((world.readout(initial)[~initial.valid] == 0).all())
    with torch.no_grad():
        permutation = [3, 0, 4, 1, 2]
        permuted = {k: (v if k in context else v[:, permutation]) for k, v in source.items()}
        p1 = world.step(world.observe(permuted), a1, **common, noise=noise1)
        p2 = world.step(p1, a2, **context2, noise=noise2)
        permutation_err = [maxdiff(world.readout(p1), world.readout(first)),
                           maxdiff(world.readout(p2), second_readout)]
        assert max(permutation_err) < 1e-11
        view_deltas = {}
        for key in ("context_mask", "paired_mask", "coord_valid"):
            removed = {**source, key: torch.zeros_like(source[key])}
            conditional = {**common, "context_mask": removed["context_mask"]}
            ablated = world.step(world.observe(removed), a1, **conditional, noise=noise1)
            view_deltas[key] = maxdiff(world.readout(first), world.readout(ablated))
        assert min(view_deltas.values()) > 1e-8
    return world, {"production_comparisons": same_seed, "gradient_l2": grad_norm,
                   "first_second_readout_permutation_maxdiff": permutation_err,
                   "removed_observed_view_readout_maxdiff": view_deltas,
                   "generated_measured_view_keys": list(second.measured_views),
                   "initial_valid_counts": source["valid"].sum(1).tolist(),
                   "calibration_location": base.latent_mean.tolist(),
                   "calibration_scale": base.latent_std.tolist()}


def coordinate_state(world, values):
    values = torch.as_tensor(values)
    z = torch.zeros(1, len(values), world.config.latent)
    z[0, :, world.config.groups] = values
    return PopulationState(z, torch.ones(z.shape[:2], dtype=torch.bool), {})


@torch.no_grad()
def distribution(world):
    cfg = world.config
    a1, a2, ref = (torch.randn(1, 1, cfg.action_dim) for _ in range(3))
    noise = torch.randn(2, 1, 8, cfg.latent)
    def run(initial):
        mid = world.step(initial, a1, reference=ref, n=8, steps=2, noise=noise[0])
        end = world.step(mid, a2, reference=ref, n=8, steps=2, noise=noise[1])
        return mid, end

    flat = coordinate_state(world, [0., 0., 0., 0.])
    wide = coordinate_state(world, [-1., -1., 1., 1.])
    flat_mean, wide_mean = (s.raw.mean(1, keepdim=True) for s in (flat, wide))
    assert torch.equal(flat_mean, wide_mean)
    m, e = run(flat)
    w, v = run(wide)
    mid_d = maxdiff(m.raw.mean(1), w.raw.mean(1))
    end_d = maxdiff(e.raw.mean(1), v.raw.mean(1))
    expression_d = maxdiff(world.readout(e).mean(1), world.readout(v).mean(1))
    assert min(mid_d, end_d, expression_d) > 1e-8
    singleton = flat.valid[:, :1]
    _, mean_end1 = run(PopulationState(flat_mean, singleton, {}))
    _, mean_end2 = run(PopulationState(wide_mean, singleton, {}))
    assert torch.equal(mean_end1.raw, mean_end2.raw)

    a = torch.tensor([-1., -1., 1., 1.])
    b = torch.tensor([-2.**0.5, 0., 0., 2.**0.5])
    moments = [[float(x.mean()), float(x.square().mean()), float(x.pow(4).mean())] for x in (a, b)]
    assert maxdiff(torch.tensor(moments[0][:2]), torch.tensor(moments[1][:2])) < 1e-12
    assert abs(moments[0][2] - moments[1][2]) > 0.99
    return {"flat_vs_wide_source_variances": [0., 1.],
            "step_1_latent_mean_maxdiff": mid_d, "step_2_latent_mean_maxdiff": end_d,
            "step_2_readout_mean_maxdiff": expression_d, "mean_only_step_2_maxdiff": 0.,
            "same_mean_variance_square_twice": {"moment_orders": [1, 2, 4], "moments": moments}}


@torch.no_grad()
def one_step_support(world):
    # SiLU(t)-SiLU(-t)=t. Their sum h is even; two neurons interpolate
    # F(x)=2 and G(x)=2+(x²-1) exactly on the queried coordinates {-1,1,2}.
    c = world.config
    action = torch.zeros(1, 1, c.action_dim)
    args = dict(reference=action, n=1, steps=1, noise=torch.zeros(1, 1, c.latent))
    x = torch.tensor([1., 2.])
    h = x * torch.tanh(x / 2)
    outputs = []
    for beta in (0., float(3 / (h[1] - h[0]))):
        m = ReusableWorld(c).double().eval()
        m.load_state_dict(world.state_dict())
        m.latent_mean.zero_()
        m.latent_std.fill_(1.)
        m.transition.drift_program.zero_()
        m.transition.drift_context.weight.zero_()
        m.transition.drift_context.bias.zero_()
        first, _, last = m.transition.drift_residual
        for layer in (first, last):
            layer.weight.zero_()
            layer.bias.zero_()
        first.weight[0, c.groups], first.weight[1, c.groups] = 1., -1.
        last.weight[0, :2] = torch.tensor([-1 + beta, 1 + beta])
        last.bias[0] = 2. - beta*h[0]
        fit_values = [m.step(coordinate_state(m, [q]), action, **args) for q in (-1., 1.)]
        next_from_plus_one = m.step(fit_values[1], action, **args)
        outputs.append([float(s.raw[0, 0, c.groups]) for s in [*fit_values, next_from_plus_one]])
    torch.testing.assert_close(torch.tensor(outputs), torch.tensor([[2., 2., 2.], [2., 2., 5.]]),
                               rtol=0., atol=1e-12)
    return {"observed_inputs": [-1., 1.], "first_two_entries_one_step_last_entry_two_steps": outputs,
            "two_step_gap": abs(outputs[0][-1] - outputs[1][-1])}


def fixed_tilt():
    p = torch.tensor([0.12, 0.21, 0.32, 0.35])
    score_a = torch.tensor([1., -0.2, 0., 0.4])
    score_b = torch.tensor([-0.4, 0.8, 0.5, -0.1])
    def tilt(mass, score):
        return torch.softmax(mass.log() + score, dim=0)
    ab, ba = tilt(tilt(p, score_a), score_b), tilt(tilt(p, score_b), score_a)
    gap = maxdiff(ab, ba)
    assert gap < 1e-12 and maxdiff(ab, tilt(p, score_a+score_b)) < 1e-12
    return {"initial_mass": p.tolist(), "score_A": score_a.tolist(), "score_B": score_b.tolist(),
            "AB": ab.tolist(), "BA": ba.tolist(), "maxdiff": gap}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(1701)
    model, r1 = interface()
    results = {"seed": 1701, "torch": torch.__version__, "device": "cpu", "dtype": "float64",
               "R1": r1, "R2": {"dispersion": distribution(model),
                                "one_step_support": one_step_support(model),
                                "fixed_tilt": fixed_tilt()}}
    Path(__file__).with_name("checks.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("R1 and R2 verified")
