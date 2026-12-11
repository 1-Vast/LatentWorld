"""Run finite synthetic controls for shared dynamics, observation, and readouts."""
import argparse
import json
from pathlib import Path

import numpy as np


def mse(prediction, target):
    return float(np.mean((prediction - target) ** 2))


def slope(inputs, outputs):
    return float(inputs @ outputs / (inputs @ inputs))


def time_control(rng):
    train_initial, test_initial = rng.normal(size=(2, 2048))
    test_hours = (1, 2, 3, 4)
    results = {}
    for name, coefficients in {
        "closed_autonomous": (0.8, 0.8, 0.8, 0.8),
        "hidden_clock_shift_after_hour_two": (0.8, 0.8, 1.35, 1.35),
    }.items():
        truth = np.cumprod(coefficients)
        train_first, train_second = truth[:2, None] * train_initial
        shared = slope(np.r_[train_initial, train_first], np.r_[train_first, train_second])
        direct_one = slope(train_initial, train_first)
        direct_two = slope(train_initial, train_second)
        # A direct polynomial in duration with identity at zero.
        linear, quadratic = np.linalg.solve([[1, 1], [2, 4]], [direct_one - 1, direct_two - 1])
        direct = lambda duration: 1 + linear * duration + quadratic * duration**2
        results[name] = {
            "true_cumulative_gain": truth.tolist(),
            "fit_shared_one_hour_gain": shared,
            "direct_duration_coefficients": [1.0, float(linear), float(quadratic)],
            "test_mse_by_hour": {
                "shared": [mse(shared**hour * test_initial, truth[hour - 1] * test_initial)
                           for hour in test_hours],
                "direct": [mse(direct(hour) * test_initial, truth[hour - 1] * test_initial)
                           for hour in test_hours],
            },
            "composition_mse_1_plus_2": {
                "shared": mse(shared**3 * test_initial, shared * shared**2 * test_initial),
                "direct": mse(direct(3) * test_initial, direct(1) * direct(2) * test_initial),
            },
        }

    points = rng.normal(size=(2048, 2))
    rotation = lambda angle: np.array([[np.cos(angle), -np.sin(angle)],
                                       [np.sin(angle), np.cos(angle)]])
    return {
        "questions": ["Q4", "Q7"],
        "prediction": "The reusable step improves unseen durations under its exact structural assumption. "
                      "A hidden clock can preserve composition in the fitted model while breaking prediction.",
        "training": "Both fits see the same exact state triples at hours 0, 1, and 2. The direct comparator "
                    "fits endpoint gains with a duration polynomial constrained to identity at zero.",
        "n_train": len(train_initial),
        "n_test": len(test_initial),
        "test_hours": test_hours,
        "held_out_hours": [3, 4],
        "cases": results,
        "rotation_alias_test": {
            "identity_vs_full_turn_hour_one_mse": mse(points, points @ rotation(2 * np.pi)),
            "identity_vs_full_turn_hour_one_half_mse": mse(points, points @ rotation(np.pi)),
        },
        "limit": "The two direct and shared parameterizations impose different extrapolation rules. "
                 "There is no comparison with a fully specified direct exponential model.",
    }


def normal_log_density(values, mean, variance):
    return -0.5 * (np.log(2 * np.pi * variance) + (values - mean) ** 2 / variance)


def shape_control(rng):
    results = {}
    location, within_variance = 0.95, 1 - 0.95**2
    n_train, n_test = 20000, 50000
    for name in ("normal", "symmetric_mixture"):
        noise = rng.normal(size=n_train + n_test)
        observations = noise
        if name == "symmetric_mixture":
            signs = rng.choice([-1, 1], size=len(noise))
            observations = signs * location + np.sqrt(within_variance) * noise
        train, test = observations[:n_train], observations[n_train:]
        mean, variance = np.mean(train), np.var(train)
        fourth_moment = np.mean((train - mean) ** 4)
        offset = np.clip((max(0.0, 3 * variance**2 - fourth_moment) / 2) ** 0.25,
                         0, np.sqrt(0.99 * variance))
        component_variance = variance - offset**2
        mixture_log_density = np.logaddexp(
            normal_log_density(test, mean - offset, component_variance),
            normal_log_density(test, mean + offset, component_variance),
        ) - np.log(2)
        results[name] = {
            "population_mean": 0,
            "population_variance": 1,
            "test_empirical_mean": float(np.mean(test)),
            "test_empirical_variance": float(np.var(test)),
            "fit_shared_mean": float(mean),
            "fit_shared_variance": float(variance),
            "fit_mixture_component_offset": float(offset),
            "fit_mixture_component_variance": float(component_variance),
            "test_mean_nll_nats": {
                "gaussian": float(-np.mean(normal_log_density(test, mean, variance))),
                "moment_matched_mixture": float(-np.mean(mixture_log_density)),
            },
        }
    return {
        "questions": ["Q5"],
        "prediction": "The fourth-moment fit improves held-out log score for strong bimodality. "
                      "The same extension offers negligible benefit for Gaussian truth.",
        "training": "Gaussian and mixture fit identical means and variances from the training split. "
                    "The symmetric mixture additionally uses the training fourth central moment.",
        "n_train_per_case": n_train,
        "n_test_per_case": n_test,
        "true_mixture_component_offset": location,
        "true_mixture_component_variance": within_variance,
        "cases": results,
        "limit": "This is a symmetric moment-fitted mixture experiment. Flow parameters and latent readback "
                 "are outside the tested mechanism.",
    }


def update_control(rng):
    n_calibration, n_test = 8192, 16384
    state = rng.normal(size=n_calibration + n_test)
    noise = rng.normal(size=len(state))
    results = {}
    for name, scale, bias in (("low_unbiased_noise", 0.2, 0),
                              ("high_unbiased_noise", 2, 0),
                              ("biased_noise", 0.5, 3)):
        observed = state + bias + scale * noise
        test, measurement = state[n_calibration:], observed[n_calibration:]
        calibration_error = observed[:n_calibration] - state[:n_calibration]
        estimated_bias, estimated_variance = np.mean(calibration_error), np.var(calibration_error)
        known_gain = 1 / (1 + scale**2)
        fitted_gain = 1 / (1 + estimated_variance)
        posterior = fitted_gain * (measurement - estimated_bias)
        posterior_sd = np.sqrt(1 - fitted_gain)
        predictions = {
            "prior_mean": np.zeros_like(test),
            "hard_replace": measurement,
            "correct_oracle_fusion": known_gain * (measurement - bias),
            "assume_zero_bias": known_gain * measurement,
            "calibrated_fusion": posterior,
        }
        results[name] = {
            "true_observation_bias": bias,
            "observation_sd": scale,
            "fitted_observation_bias": float(estimated_bias),
            "fitted_observation_variance": float(estimated_variance),
            "fitted_gain": float(fitted_gain),
            "test_mse": {method: mse(prediction, test) for method, prediction in predictions.items()},
            "calibrated_nominal_90_percent_coverage": float(
                np.mean(np.abs(test - posterior) <= 1.6448536269514722 * posterior_sd)),
        }
    return {
        "questions": ["Q6"],
        "prediction": "Calibrated fusion improves on both single-source estimates. Unmodeled bias can make "
                      "an otherwise correctly weighted update worse than the prior.",
        "training": "Known standard normal prior. Bias and measurement variance are estimated from an "
                    "independent paired calibration split.",
        "n_calibration": n_calibration,
        "n_test": n_test,
        "cases": results,
        "limit": "Calibration uses paired truth and additive Gaussian errors. State-dependent errors "
                 "and unpaired calibration are outside the tested setting.",
    }


def middle_control(rng):
    n_train, n_test = 4096, 8192
    initial_fit, initial_readout = rng.normal(size=(2, n_train))
    test_initial = rng.normal(size=n_test)
    residual_fit, residual_readout = rng.normal(size=(2, n_train))
    test_residual = rng.normal(size=n_test)
    result = {}
    for name, residual_sd in (("predictable_middle", 0.05), ("unobserved_middle_innovation", 1.4)):
        train_middle = 0.65 * initial_fit + residual_sd * residual_fit
        readout_middle = 0.65 * initial_readout + residual_sd * residual_readout
        test_middle = 0.65 * test_initial + residual_sd * test_residual
        true_readout_gain = -1.3
        transition = slope(initial_fit, train_middle)
        readout = slope(readout_middle, true_readout_gain * readout_middle)
        direct = slope(initial_readout, true_readout_gain * readout_middle)
        predicted = transition * test_initial
        shuffled = test_middle.copy()
        for stratum in (test_initial < 0, test_initial >= 0):
            shuffled[stratum] = np.roll(test_middle[stratum], 1)
        target = true_readout_gain * test_middle
        scores = {
            "oracle_middle": mse(readout * test_middle, target),
            "predicted_middle": mse(readout * predicted, target),
            "predicted_middle_plus_offset_0_5": mse(readout * (predicted + 0.5), target),
            "within_initial_sign_swap": mse(readout * shuffled, target),
            "initial_as_middle": mse(readout * test_initial, target),
            "direct_initial_fit": mse(direct * test_initial, target),
        }
        result[name] = {
            "middle_innovation_sd": residual_sd,
            "fitted_transition": transition,
            "fitted_independent_readout": readout,
            "fitted_direct": direct,
            "middle_prediction_mse": mse(predicted, test_middle),
            "endpoint_mse": scores,
            "retention_relative_to_initial_as_middle": (
                (scores["initial_as_middle"] - scores["predicted_middle"])
                / (scores["initial_as_middle"] - scores["oracle_middle"])),
            "fraction_of_outcome_variance_captured_by_predicted_middle": (
                1 - scores["predicted_middle"] / float(np.var(target))),
        }
    return {
        "questions": ["Q8"],
        "prediction": "A jointly compatible predicted middle state transfers to an independently fitted "
                      "readout. Fresh hidden innovation raises the irreducible gap to an observed middle.",
        "training": "Disjoint first-step training and independent readout training sets. The readout trains "
                    "exclusively on observed middle states. Both inputs remain frozen at test time.",
        "n_train_per_fit_per_case": n_train,
        "n_test_per_case": n_test,
        "cases": result,
        "limit": "The linear direct fit uses initial states plus endpoint labels from the readout split. "
                 "This control measures interface transfer and response to a coordinate offset. "
                 "The initial-as-middle baseline can yield high relative retention even when the "
                 "explained fraction of endpoint variation is low.",
    }


def alignment_control(rng):
    old_states = rng.normal(size=(3, 1024, 2))
    transition_train, paired_anchor, test = old_states
    true_transition = np.array([[0.85, 0.45], [0.0, 0.65]])
    changed_basis = np.array([[0.0, 1.0], [-1.0, 0.0]])
    target = test @ true_transition
    fitted_transition = np.linalg.lstsq(transition_train, transition_train @ true_transition, rcond=None)[0]
    fitted_anchor = np.linalg.lstsq(paired_anchor @ changed_basis, paired_anchor, rcond=None)[0]
    fitted_transition_in_new_basis = np.linalg.lstsq(
        paired_anchor @ changed_basis, paired_anchor @ true_transition @ changed_basis, rcond=None,
    )[0]
    new_coordinates = test @ changed_basis
    predictions = {
        "frozen_coordinates": test @ fitted_transition,
        "rotated_using_old_weights_without_alignment": new_coordinates @ fitted_transition @ fitted_anchor,
        "rotated_using_paired_alignment": new_coordinates @ fitted_anchor @ fitted_transition,
        "rotated_using_recalibrated_transition": (
            new_coordinates @ fitted_transition_in_new_basis @ fitted_anchor),
    }
    return {
        "questions": ["Q11"],
        "prediction": "A coordinate change with noncommuting dynamics breaks reused weights. Paired "
                      "anchor alignment or recalibration restores compatibility.",
        "n_train": len(transition_train),
        "n_paired_anchors": len(paired_anchor),
        "n_test": len(test),
        "test_next_state_mse_in_original_coordinates": {
            key: mse(value, target) for key, value in predictions.items()},
        "limit": "The anchor is an invertible orthogonal map fit on exact pairs. Full four-stage joint "
                 "optimization and incomplete or noisy alignment are outside the tested setting.",
    }


def run():
    seed = 20261207
    names_and_checks = {
        "shared_transition_and_time": time_control,
        "distribution_shape": shape_control,
        "observation_update": update_control,
        "independent_middle_readout": middle_control,
        "stage_coordinate_alignment": alignment_control,
    }
    seeds = np.random.SeedSequence(seed).spawn(len(names_and_checks))
    return {
        "scope": "Abstract synthetic controls on CPU",
        "seed": seed,
        "numpy_version": np.__version__,
        **{name: check(np.random.default_rng(child_seed))
           for (name, check), child_seed in zip(names_and_checks.items(), seeds, strict=True)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
