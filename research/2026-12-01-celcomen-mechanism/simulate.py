"""Finite tests of a masked direct input and an unrestricted propagator."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from local_transition import LocalTransition, fit


SEEDS = (13, 23, 41, 59, 73, 97)
ACTIONS = np.array([[0., 0.], [1., 0.], [0., 1.]])
MASK = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=bool)
DISPLACED = np.roll(MASK, 1, axis=1)
ARMS = {
    "no_action": (np.zeros_like(MASK), False),
    "dense_additive": (np.ones_like(MASK), False),
    "local_additive": (MASK, False),
    "local_bilinear": (MASK, True),
    "displaced_bilinear": (DISPLACED, True),
    "dense_bilinear": (np.ones_like(MASK), True),
}


def truth(displaced=False, additive=False):
    drift = np.array([[.62, .12, 0, 0], [.27, .58, 0, 0],
                      [0, .35, .54, 0], [.2, 0, .32, .48]])
    forcing = np.array([[.52, 0, 0, 0], [0, -.41, 0, 0]])
    modulation = np.zeros((2, 4, 4))
    if not additive:
        modulation[0, 0] = [.07, -.38, .08, 0.]
        modulation[1, 1] = [.48, -.06, .04, .02]
    if displaced:
        forcing = np.roll(forcing, 1, axis=1)
        modulation = np.roll(modulation, 1, axis=1)
    return LocalTransition(drift, np.array([.03, -.02, .02, 0.]), forcing, modulation)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def interaction(model, state, first, second):
    def terminal(j, k):
        return model.step(model.step(state, ACTIONS[j]), ACTIONS[k])
    return terminal(first, second) - terminal(first, 0) - terminal(0, second) + terminal(0, 0)


def evaluate(model, actual, initial, schedule, target_path, true_order, true_contrast):
    predicted = model.rollout(initial, schedule)
    reference = model.rollout(initial, np.zeros_like(schedule[:2]))
    order = interaction(model, initial, 1, 2) - interaction(model, initial, 2, 1)
    return {
        **{f"rmse_h{h}": rms(predicted[h-1] - target_path[h-1]) for h in (1, 2, 4)},
        "contrast_h2_rmse": rms(predicted[1] - reference[1] - true_contrast),
        "order_interaction_rmse": rms(order - true_order),
        "direct_forcing_rmse": rms(model.forcing - actual.forcing),
        "state_modulation_rmse": rms(model.modulation - actual.modulation),
    }


def run_regime(seed, regime):
    rng = np.random.default_rng(seed)
    source_law = truth(displaced=regime == "displaced", additive=regime == "additive")
    target_law = truth(displaced=True) if regime == "changed_target_environment" else source_law
    train = rng.normal(size=(72, 4)) + np.repeat([[-.35, .25, 0., 0.], [.35, -.25, 0., 0.]], 36, axis=0)
    action = ACTIONS[rng.permutation(np.tile([0, 1, 2], 24))]
    future = source_law.step(train, action) + rng.normal(0, .12, size=train.shape)
    initial = rng.normal(size=(128, 4)) + [.6, -.45, .3, -.2]
    schedule = ACTIONS[rng.integers(0, 3, size=(4, len(initial)))]
    target_path = target_law.rollout(initial, schedule)
    true_order = interaction(target_law, initial, 1, 2) - interaction(target_law, initial, 2, 1)
    true_contrast = target_path[1] - target_law.rollout(initial, np.zeros_like(schedule[:2]))[1]
    scores = {}
    for label, (mask, modulated) in ARMS.items():
        model, designs = fit(train, action, future, mask, modulated=modulated)
        assert all(d["rank"] == d["columns"] for d in designs)
        scores[label] = evaluate(model, target_law, initial, schedule, target_path, true_order, true_contrast)
        scores[label]["parameters"] = sum(d["columns"] for d in designs)
        np.testing.assert_allclose(model.step(initial, ACTIONS[0]), initial @ model.drift.T + model.offset)
    return scores


def analytic_checks():
    model = truth()
    state = np.array([.4, -.3, .1, .2])
    direct = model.step(state, ACTIONS[1]) - model.step(state, ACTIONS[0])
    delayed = model.rollout(state, ACTIONS[[1, 0]])[-1] - model.rollout(state, ACTIONS[[0, 0]])[-1]
    ia = interaction(model, state, 1, 2)
    np.testing.assert_allclose(ia, model.modulation[1] @ direct, atol=1e-14)
    assert np.all(direct[~MASK[0]] == 0.) and np.linalg.norm(delayed[~MASK[0]]) > .1
    np.testing.assert_allclose(interaction(replace(model, modulation=np.zeros_like(model.modulation)),
                                           state, 1, 2), 0., atol=1e-14)
    # The same intermediate observation and single-action training outcomes
    # admit two different ordered outcomes and opposite second-action choices.
    sequences = [(0, 0), (1, 0), (0, 1), (1, 1)]
    outcomes = [[b * (1 + sign * 2 * a) for a, b in sequences] for sign in (1, -1)]
    assert outcomes[0][:3] == outcomes[1][:3] and outcomes[0][3] * outcomes[1][3] < 0
    # Continuous generator x1'=u, x2'=kx1. A finite observation interval
    # already contains a downstream response even with exact data.
    intervals = np.array([.25, .5, 1.])
    integrated = np.column_stack((intervals, .5 * intervals**2))
    return {"direct_delta": direct.tolist(), "post_one_reference_step_delta": delayed.tolist(),
            "factorial_ab": ia.tolist(), "hidden_memory_outcomes_00_A0_0B_AB": outcomes,
            "continuous_local_generator": {"intervals": intervals.tolist(), "observed_delta": integrated.tolist()}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results = {}
    for regime in ("local", "additive", "displaced", "changed_target_environment"):
        raw = {str(seed): run_regime(seed, regime) for seed in SEEDS}
        macro = {arm: {metric: float(np.mean([v[arm][metric] for v in raw.values()]))
                       for metric in raw[str(SEEDS[0])][arm]} for arm in ARMS}
        results[regime] = {"mean": macro, "by_seed": raw}
    sources = [Path(__file__), Path(__file__).with_name("local_transition.py")]
    receipt = {"seeds": SEEDS, "python": sys.version.split()[0], "numpy": np.__version__,
               "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
               "analytic_checks": analytic_checks(), "regimes": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
