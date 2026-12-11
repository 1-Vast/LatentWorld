"""R3 Round 5: cross-environment swap of a reference-centered response."""

import csv
from itertools import product
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SEEDS = tuple(range(5100, 5108))
SCENARIOS = {
    "shared": (False, 1.0),
    "changed": (True, 1.0),
    "changed_weak_support": (True, 0.05),
}
BACKGROUND = np.array([[0.30, 0.50, -0.20, 0.25], [-0.40, -0.30, 0.40, -0.15]])
REFERENCE = 0.0
HELD_OUT = 0.5
TRAIN_ACTIONS = (-1.0, REFERENCE, 1.0)
MIN_STRENGTH = 0.10
UNIT_COUNT = 8


def design(state, action):
    x1, x2 = state.T
    action = np.broadcast_to(action, x1.shape)
    background = np.column_stack((np.ones(len(state)), x1, x2, action))
    mechanism = (action - REFERENCE)[:, None] * state
    return background, mechanism


def fit(design_matrix, outcome):
    return np.linalg.lstsq(design_matrix, outcome, rcond=None)[0]


def train(state, env, truth, rng, sham_rng):
    # State frequencies differ across environments while all grid points remain present.
    expanded = np.repeat(state, 1 + 2 * ((-1) ** env * state[:, 0] > 0), axis=0)
    x = np.tile(np.repeat(expanded, len(TRAIN_ACTIONS), axis=0), (UNIT_COUNT, 1))
    action = np.tile(TRAIN_ACTIONS, UNIT_COUNT * len(expanded))
    background, mechanism = design(x, action)
    unit_noise = np.repeat(rng.normal(0, 0.06, UNIT_COUNT), len(x) // UNIT_COUNT)
    outcome = background @ BACKGROUND[env] + mechanism @ truth
    outcome += unit_noise + rng.normal(0, 0.06, len(outcome))
    fitted = fit(np.column_stack((background, mechanism)), outcome)
    sham = mechanism.copy()
    for condition in TRAIN_ACTIONS:
        mask = action == condition
        sham[mask] = sham_rng.permutation(sham[mask])
    sham_fitted = fit(np.column_stack((background, sham)), outcome)
    flexible = fit(
        np.column_stack((background, mechanism, x**2, x[:, 0] * x[:, 1], action**2)),
        outcome,
    )
    residual = mechanism - background @ fit(background, mechanism)
    singular = np.linalg.svd(residual, compute_uv=False) / np.sqrt(len(x))
    return background, mechanism, outcome, fitted, sham_fitted, flexible, singular


def rms(error):
    return float(np.sqrt(np.mean(error**2)))


def evaluate(scenario, seed):
    changed, width = SCENARIOS[scenario]
    truth = np.array([[0.80, 0.55], [0.80, -0.70 if changed else 0.55]])
    grid = np.array(list(product(np.linspace(-1, 1, 5), repeat=2)))
    training_states = [grid * [1, 1], grid * [1, width]]
    # This explicitly enumerated grid lies inside both factorial support hulls.
    test_state = grid * [1, width]
    streams = list(map(np.random.default_rng, np.random.SeedSequence(seed).spawn(6)))
    fits = [
        train(training_states[env], env, truth[env], streams[env], streams[env + 2])
        for env in range(2)
    ]
    b0, m0, y0 = fits[0][:3]
    b1, m1, y1 = fits[1][:3]
    pooled_design = np.block([[b0, np.zeros_like(b0), m0], [np.zeros_like(b1), b1, m1]])
    pooled = fit(pooled_design, np.concatenate((y0, y1)))
    ref_background, ref_mechanism = design(test_state, REFERENCE)
    test_background, test_mechanism = design(test_state, HELD_OUT)
    delta_background = test_background - ref_background
    delta_mechanism = test_mechanism - ref_mechanism
    common_singular = np.linalg.svd(delta_mechanism, compute_uv=False) / np.sqrt(len(test_state))
    singular = np.vstack((fits[0][6], fits[1][6], common_singular))
    assert HELD_OUT not in TRAIN_ACTIONS
    assert min(TRAIN_ACTIONS) < HELD_OUT < max(TRAIN_ACTIONS)
    assert all(np.all(np.abs(test_state) <= np.max(np.abs(x), axis=0)) for x in training_states)
    assert np.array_equal(ref_mechanism, np.zeros_like(ref_mechanism))
    assert np.count_nonzero(singular > 1e-12, axis=1).tolist() == [2, 2, 2]
    strength_pass = bool(singular.min() >= MIN_STRENGTH)
    cert = {
        "scenario": scenario,
        "seed": seed,
        "train_A_singular": singular[0].tolist(),
        "train_B_singular": singular[1].tolist(),
        "common_test_singular": singular[2].tolist(),
        "common_state_span": np.ptp(test_state, axis=0).tolist(),
        "population_beta": truth.tolist(),
        "fitted_beta": [f[3][4:].tolist() for f in fits],
        "sham_beta": [f[4][4:].tolist() for f in fits],
        "strength_pass": strength_pass,
    }
    rows = []
    for target, donor in ((0, 1), (1, 0)):
        local = fits[target][3]
        swapped = fits[donor][3][4:]
        sham = fits[donor][4][4:]
        flexible = fits[target][5]
        pooled_background = pooled[4 * target : 4 * (target + 1)]
        baseline_at_ref = ref_background @ local[:4]
        for beta in (local[4:], swapped, sham):
            assert np.array_equal(baseline_at_ref + ref_mechanism @ beta, baseline_at_ref)
        expected = delta_background @ BACKGROUND[target] + delta_mechanism @ truth[target]
        predictions = {
            "local": delta_background @ local[:4] + delta_mechanism @ local[4:],
            "swap": delta_background @ local[:4] + delta_mechanism @ swapped,
            "sham": delta_background @ local[:4] + delta_mechanism @ sham,
            "pooled": delta_background @ pooled_background + delta_mechanism @ pooled[8:],
            "flexible_local": (
                delta_background @ flexible[:4] + delta_mechanism @ flexible[4:6]
                + (HELD_OUT**2 - REFERENCE**2) * flexible[-1]
            ),
        }
        for unit in range(UNIT_COUNT):
            # The paired endpoint subtraction cancels the additive unit offset algebraically.
            noise = streams[target + 4].normal(0, 0.06, (2, len(test_state)))
            observed = expected + (noise[1] - noise[0])
            row = {"scenario": scenario, "seed": seed, "target": target, "unit": unit}
            for arm, predicted in predictions.items():
                row[f"{arm}_observed_rmse"] = rms(predicted - observed)
                row[f"{arm}_population_rmse"] = rms(predicted - expected)
            rows.append(row)
    return rows, cert


def main():
    rows = []
    certificates = []
    for scenario, seed in product(SCENARIOS, SEEDS):
        new_rows, cert = evaluate(scenario, seed)
        rows.extend(new_rows)
        certificates.append(cert)
    metrics = [field for field in rows[0] if field.endswith("_rmse")]
    summary = {}
    for scenario in SCENARIOS:
        scenario_rows = [row for row in rows if row["scenario"] == scenario]
        means = {m: float(np.mean([r[m] for r in scenario_rows])) for m in metrics}
        direction = {}
        for target in range(2):
            subset = [r for r in scenario_rows if r["target"] == target]
            direction[str(target)] = {m: float(np.mean([r[m] for r in subset])) for m in metrics}
        seed_deltas = [
            float(np.mean([
                r["swap_population_rmse"] - r["local_population_rmse"]
                for r in scenario_rows if r["seed"] == seed
            ]))
            for seed in SEEDS
        ]
        summary[scenario] = {
            "n_evaluation_units": len(scenario_rows),
            "macro_unit_rmse": means,
            "macro_unit_rmse_by_target": direction,
            "seedwise_swap_minus_local_population_rmse": seed_deltas,
        }
    assert len(rows) == 384
    assert [c["strength_pass"] for c in certificates] == [True] * 16 + [False] * 8
    shared, changed, weak = [summary[s]["macro_unit_rmse"] for s in SCENARIOS]
    assert shared["swap_population_rmse"] < 0.05 < shared["sham_population_rmse"]
    assert changed["swap_population_rmse"] > 0.25 > weak["swap_population_rmse"]
    receipt = {
        "seeds": SEEDS,
        "train_actions": TRAIN_ACTIONS,
        "reference_action": REFERENCE,
        "held_out_action": HELD_OUT,
        "reference_mechanism_cancels_exactly": True,
        "minimum_singular_strength": MIN_STRENGTH,
        "summary": summary,
        "certificates": certificates,
    }
    (ROOT / "result.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    with (ROOT / "unit_scores.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
