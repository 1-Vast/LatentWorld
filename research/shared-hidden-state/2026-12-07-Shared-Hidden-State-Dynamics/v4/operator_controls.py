"""Run deterministic, abstract RFST and CLOB controls on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np


TOL = 1e-12


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=TOL, rtol=0)


def max_error(actual, expected):
    return float(np.max(np.abs(actual - expected)))


def reference_factorization():
    states = np.array([[0.0, -1.0], [0.0, 1.0], [1.0, 0.0]])
    reference = states[:, 0]
    target = states.sum(axis=1)
    close(reference[:2], [0.0, 0.0])
    close(target[:2], [-1.0, 1.0])

    augmented_reference = states + [1.0, 0.0]
    composed_target = augmented_reference.sum(axis=1) - 1.0
    close(composed_target, target)
    close(augmented_reference - states, np.tile([1.0, 0.0], (len(states), 1)))

    # Reversing reference trajectories preserves unordered parallel endpoint pairs.
    origins = np.array([0.0, 1.0])
    world_a_reference = origins.copy()
    world_b_reference = 1.0 - origins
    world_a_target = 2.0 * world_a_reference + 1.0
    world_b_target = 2.0 * world_b_reference + 1.0
    parallel_a = np.column_stack((world_a_reference, world_a_target))
    parallel_b = np.column_stack((world_b_reference, world_b_target))
    close(parallel_a, parallel_b[np.argsort(parallel_b[:, 0])])
    close(world_b_target - world_a_target, [2.0, -2.0])
    return {
        "source_states": states.tolist(),
        "reference_endpoints": reference.tolist(),
        "target_endpoints": target.tolist(),
        "fiber_target_gap": float(abs(target[1] - target[0])),
        "augmented_reference_endpoints": augmented_reference.tolist(),
        "augmented_composition_max_error": max_error(composed_target, target),
        "parallel_pairs_in_both_worlds": parallel_a.tolist(),
        "parallel_pairs_max_error": max_error(parallel_a, parallel_b[::-1]),
        "world_a_advances": world_a_target.tolist(),
        "world_b_advances": world_b_target.tolist(),
        "world_origins": origins.tolist(),
    }


def design_features(state, gamma):
    return np.outer([1.0, *gamma], state).ravel()


def low_rank_basis():
    baseline = np.array([[0.75, 0.25], [-0.25, 1.0]])
    left = np.eye(2)
    right = np.array([[1.0, 1.0], [1.0, -1.0]])
    basis = np.stack([np.outer(left[:, i], right[:, i]) for i in range(2)])

    def matrix(gamma, directions=basis):
        return baseline + gamma[0] * directions[0] + gamma[1] * directions[1]

    def design(states, coefficients):
        pairs = [(state, gamma) for gamma in coefficients for state in states]
        features = np.stack([design_features(s, g) for s, g in pairs])
        targets = np.stack([matrix(g) @ s for s, g in pairs])
        return features, targets

    states = np.array([[-1.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    gammas = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    features, targets = design(states, gammas)
    fit, _, rank, spectrum = np.linalg.lstsq(features, targets, rcond=TOL)
    truth = np.concatenate([baseline.T, basis[0].T, basis[1].T])
    close(fit, truth)
    np.testing.assert_equal(rank, features.shape[1])
    recovered_basis = fit.reshape(3, 2, 2).transpose(0, 2, 1)[1:]
    np.testing.assert_array_equal(np.linalg.matrix_rank(recovered_basis, tol=TOL), [1, 1])

    initial = np.array([0.4, -0.7])
    path = np.array([[0.25, -0.5], [0.5, 0.25], [-0.25, 0.5]])
    true_state = predicted_state = initial
    gauge = np.array([[1.0, 1.0], [0.0, 2.0]])
    gauge_inverse = np.linalg.inv(gauge)
    transformed_state = gauge @ initial
    readout = np.array([1.0, -1.0])
    errors, readout_errors = [], []
    for gamma in path:
        true_state = matrix(gamma) @ true_state
        predicted_state = design_features(predicted_state, gamma) @ fit
        transformed_state = (gauge @ matrix(gamma) @ gauge_inverse) @ transformed_state
        close(predicted_state, true_state)
        close(readout @ gauge_inverse @ transformed_state, readout @ true_state)
        errors.append(max_error(predicted_state, true_state))
        readout_errors.append(float(abs(readout @ gauge_inverse @ transformed_state - readout @ true_state)))

    scales = np.array([2.0, -3.0])
    scaled_left, scaled_right = left * scales, right / scales
    rescaled_basis = np.stack([np.outer(scaled_left[:, i], scaled_right[:, i]) for i in range(2)])
    close(rescaled_basis, basis)

    restricted_states = np.array([[-1.0, 0.0], [1.0, 0.0]])
    restricted, restricted_targets = design(restricted_states, gammas)
    _, _, restricted_rank, restricted_spectrum = np.linalg.lstsq(restricted, restricted_targets, rcond=TOL)
    np.testing.assert_equal(restricted_rank, 3)
    alternative = basis.copy()
    alternative[0, 0, 1] += 1.0
    np.testing.assert_equal(np.linalg.matrix_rank(alternative[0]), 1)
    alternative_truth = np.concatenate([baseline.T, alternative[0].T, alternative[1].T])
    close(restricted @ alternative_truth, restricted_targets)
    query = design_features([0.0, 1.0], [1.0, 0.0])
    query_gap = max_error(query @ alternative_truth, query @ truth)
    close(query_gap, 1.0)

    def query_support(training):
        weights = query @ np.linalg.pinv(training, rcond=TOL)
        return float(np.linalg.norm(query - weights @ training)), float(weights @ weights)

    full_residual, full_leverage = query_support(features)
    restricted_residual, restricted_projected_leverage = query_support(restricted)
    close(full_residual, 0.0)
    close(restricted_residual, np.sqrt(2.0))
    return {
        "baseline": baseline.tolist(),
        "rank_one_directions": basis.tolist(),
        "training_states": states.tolist(),
        "training_condition_coefficients": gammas.tolist(),
        "design_rank": int(rank),
        "design_singular_values": spectrum.tolist(),
        "coefficient_recovery_max_error": max_error(fit, truth),
        "held_out_initial_state": initial.tolist(),
        "held_out_path_coefficients": path.tolist(),
        "held_out_prefix_max_errors": errors,
        "latent_coordinate_change": gauge.tolist(),
        "latent_coordinate_readout_max_errors": readout_errors,
        "factor_scales": scales.tolist(),
        "factor_rescaling_max_error": max_error(rescaled_basis, basis),
        "restricted_states": restricted_states.tolist(),
        "restricted_design_rank": int(restricted_rank),
        "restricted_design_singular_values": restricted_spectrum.tolist(),
        "restricted_alternative_first_direction": alternative[0].tolist(),
        "restricted_alternative_fit_max_error": max_error(restricted @ alternative_truth, restricted_targets),
        "query_state": [0.0, 1.0],
        "query_condition_coefficients": [1.0, 0.0],
        "query_full_design_projection_residual": full_residual,
        "query_full_design_leverage": full_leverage,
        "query_restricted_design_projection_residual": restricted_residual,
        "query_restricted_projected_leverage": restricted_projected_leverage,
        "query_alternative_endpoint_gap": query_gap,
    }


def expectation_closure():
    states = np.array([-1.0, 0.0, 1.0])
    observables = np.column_stack((np.ones(3), states))
    kernels = [(1.0 - p) * np.eye(3) + p * np.fliplr(np.eye(3)) for p in (0.25, 0.125, 0.375)]
    mass_at_zero = np.array([0.0, 1.0, 0.0])
    endpoint_mixture = np.array([0.5, 0.0, 0.5])
    initial_laws = np.stack((mass_at_zero, endpoint_mixture, np.eye(3)[0]))
    laws, moments = initial_laws, initial_laws @ observables
    errors = []
    for probability, kernel in zip((0.25, 0.125, 0.375), kernels):
        operator = np.diag([1.0, 1.0 - 2.0 * probability])
        close(kernel @ observables, observables @ operator.T)
        laws = laws @ kernel
        moments = moments @ operator.T
        close(moments, laws @ observables)
        errors.append(max_error(moments, laws @ observables))
    close(moments[0], moments[1])
    distribution_gap = float(np.abs(laws[0] - laws[1]).sum() / 2.0)
    close(distribution_gap, 1.0)
    nonlinear_means = initial_laws[:2] @ (states**2)
    close(nonlinear_means, [0.0, 1.0])
    return {
        "state_values": states.tolist(),
        "sign_flip_probabilities": [0.25, 0.125, 0.375],
        "initial_laws": initial_laws.tolist(),
        "closed_prefix_moment_max_errors": errors,
        "equal_moments_different_laws_total_variation": distribution_gap,
        "nonlinear_step_next_means": nonlinear_means.tolist(),
    }


def affine_order():
    start = np.array([1.0, 2.0, -1.0])
    first = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    cases = {
        "linear_and_affine_order_effect": (
            first, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 1.0, 1.0]]), [-4.0, 0.0]
        ),
        "offset_only_order_effect": (first, np.diag([1.0, 2.0, 2.0]), [1.0, 0.0]),
        "commuting_translations": (
            np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]), [0.0, 0.0]
        ),
    }
    results = {}
    for name, (a, b, expected) in cases.items():
        ab = b @ (a @ start)
        ba = a @ (b @ start)
        commutator = b @ a - a @ b
        close(ab - ba, commutator @ start)
        close((ab - ba)[1:], expected)
        results[name] = {
            "M_a": a.tolist(), "M_b": b.tolist(), "ab": ab[1:].tolist(), "ba": ba[1:].tolist(),
            "ab_minus_ba": (ab - ba)[1:].tolist(),
            "linear_commutator_norm": float(np.linalg.norm(commutator[1:, 1:])),
        }
    close(results["offset_only_order_effect"]["linear_commutator_norm"], 0.0)
    close(results["commuting_translations"]["linear_commutator_norm"], 0.0)
    return {"start": start[1:].tolist(), **results}


def generator_alias():
    speed_a, speed_b = np.pi / 2.0, 5.0 * np.pi / 2.0

    def rotation(speed, duration):
        angle = speed * duration
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s], [s, c]])

    step_a, step_b = rotation(speed_a, 1.0), rotation(speed_b, 1.0)
    close(step_a, step_b)
    for speed, step in ((speed_a, step_a), (speed_b, step_b)):
        close(rotation(speed, 0), np.eye(2))
        close(rotation(speed, 3), np.linalg.matrix_power(step, 3))
    half_gap = float(np.linalg.norm((rotation(speed_a, 0.5) - rotation(speed_b, 0.5))[:, 0]))
    close(half_gap, 2.0)
    return {
        "angular_speeds": [speed_a, speed_b],
        "unit_duration_matrix_max_gap": max_error(step_a, step_b),
        "three_step_matrix_max_gap": max_error(np.linalg.matrix_power(step_a, 3), np.linalg.matrix_power(step_b, 3)),
        "half_duration_endpoint_l2_gap": half_gap,
    }


def run():
    return {
        "scope": "SYNTHETIC_ONLY",
        "dtype": "float64",
        "random_seed": None,
        "absolute_tolerance": TOL,
        "M04": reference_factorization(),
        "M05": {**low_rank_basis(), "expectation_closure": expectation_closure()},
        "M06": affine_order(),
        "M11": generator_alias(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    results = run()
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
