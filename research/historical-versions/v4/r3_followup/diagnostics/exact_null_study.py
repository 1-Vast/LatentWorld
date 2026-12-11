"""Enumerate an inert Bernoulli endpoint and two admissible transport mechanisms.

Run this file with Python and NumPy. It reads the two original R3 ZIPs with
zipimport and writes exact_null_study.json beside this script. Training,
validation and evaluation each integrate the law of fresh independent units.
The resulting risks are population expectations evaluated in floating point.
"""
import hashlib
import json
from math import comb
from pathlib import Path
import platform
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ARCHIVES = {}
for package in ("src", "research"):
    archive = HERE.parents[1] / f"LatentCellWorld_{package}_R3.zip"
    sys.path.insert(0, f"{archive}/{archive.stem}/{package}")
    ARCHIVES[archive.name] = hashlib.sha256(archive.read_bytes()).hexdigest()

from lcw_mechanism.evaluation.distribution import energy_distance, mmd_rbf, weighted_moments
from lcw_research.baselines import ContrastKernelRidge, ContrastRidge, contrast_features
from lcw_research.susceptibility import SharedSusceptibility
from lcw_research.transport import balanced_sinkhorn, barycentric_projection


N = 16
P = 0.25
ALPHAS = (0.001, 0.1, 10.0)


def select_readout(means, probabilities):
    # The abstract coordinate is the recorded endpoint. R3 selects its delta
    # readout using true validation deltas before comparing the response arms.
    delta = (means[None, :] - means[:, None]).reshape(-1, 1)
    weights = np.outer(probabilities, probabilities).ravel()
    trials = []
    for alpha in ALPHAS:
        model = ContrastRidge(alpha).fit(delta, delta, sample_weights=weights)
        risk = float(weights @ np.abs(model.predict(delta) - delta).ravel())
        trials.append((risk, alpha, model))
    return min(trials, key=lambda trial: trial[0])


def evaluate_null(means, probabilities, readout, independent_sources):
    if independent_sources:
        variance_source = np.repeat(means, len(means))
        baseline = np.tile(means, len(means))
        weights = np.outer(probabilities, probabilities).ravel()
    else:
        variance_source = baseline = means
        weights = probabilities
    variance = variance_source * (1.0 - variance_source)
    cov = variance[:, None, None]
    actions = np.ones((len(baseline), 1))
    # All training criteria have squared loss. Averaging over the independent
    # endpoint conditional on the source gives the same parameter minimizer.
    expected_delta = (P - baseline)[:, None]
    labels = [f"support_pattern_{i}" for i in range(len(weights))]
    mean_features = contrast_features(baseline[:, None], actions)
    moment_features = np.column_stack([baseline, variance])

    def risk(prediction):
        # K=1 makes each unit's metric |predicted mean - observed mean|.
        errors = np.abs(prediction.reshape(-1, 1) - means[None, :])
        return float(weights @ (errors @ probabilities))

    def susceptibility(alpha, mode):
        fitted = SharedSusceptibility(alpha=alpha, coordinate_id="binary_coordinate",
                                      action_schema_id="inert_unit_label").fit(
            cov, actions, expected_delta, training_units=labels,
            population_weights=weights, mode=mode)
        delta = fitted.predict(cov, actions)
        return fitted, delta

    results = {}
    for mode in ("refit", "zero"):
        trials = []
        for alpha in ALPHAS:
            fitted, delta = susceptibility(alpha, mode)
            score = risk(baseline + readout.predict(delta).ravel())
            trials.append({"alpha": alpha, "unit_macro_rmse": score,
                           "H": float(fitted.self_operator_[0, 0]),
                           "mechanism_residual_rank": fitted.rank_certificate_["residual_rank"]})
        results[mode] = min(trials, key=lambda trial: trial["unit_macro_rmse"])

    for arm in ("mean_action_ridge", "moment_contrast_krr"):
        trials = []
        for alpha in ALPHAS:
            if arm == "mean_action_ridge":
                model = ContrastRidge(alpha).fit(mean_features, expected_delta, sample_weights=weights)
                delta = model.predict(mean_features)
            else:
                model = ContrastKernelRidge(alpha).fit(moment_features, actions, expected_delta,
                                                       sample_weights=weights)
                delta = model.predict(moment_features, actions)
            trials.append({"alpha": alpha, "unit_macro_rmse": risk(baseline + delta.ravel())})
        results[arm] = min(trials, key=lambda trial: trial["unit_macro_rmse"])

    model, delta = susceptibility(0, "refit")
    results["unregularized_identity_readout"] = {
        "H": float(model.self_operator_[0, 0]), "unit_macro_rmse": risk(baseline + delta.ravel())}
    cov_v_delta = float(weights @ ((variance - weights @ variance) * expected_delta.ravel()))
    theoretical_cov = 0.0 if independent_sources else -(N - 1) * P * (1 - P) * (1 - 2 * P) / N**2
    np.testing.assert_allclose(cov_v_delta, theoretical_cov, atol=1e-14)
    return {"distinct_source_observations": N * (1 + int(independent_sources)),
            "enumerated_source_patterns": len(weights),
            "covariance_of_source_variance_and_delta": cov_v_delta, "arms": results}


def evaluate_transport():
    states = np.array([[-1.0], [1.0]])
    cost = (states - states.T)**2
    rows = []
    for epsilon in (1.0, 4.0):
        transport = balanced_sinkhorn(cost, epsilon=epsilon)
        switched_mass = float(np.trace(np.fliplr(transport.plan)))
        projected = barycentric_projection(transport, states)
        projected_variance = float(weighted_moments(projected)[1][0, 0])
        np.testing.assert_allclose(switched_mass, 1 / (1 + np.exp(4 / epsilon)))
        np.testing.assert_allclose(projected_variance, np.tanh(2 / epsilon)**2)
        rows.append({"epsilon": epsilon, "switch_fraction": switched_mass,
                     "barycentric_variance": projected_variance,
                     "max_marginal_error": transport.max_marginal_error})
    return {"marginals": "Equal probability at -1 and +1 on both sides.",
            "admissible_switch_fraction": [0.0, 1.0], "observed_endpoint_variance": 1.0,
            "endpoint_energy_identity_vs_swap": energy_distance(states, states[::-1]),
            "endpoint_mmd2_identity_vs_swap": mmd_rbf(states, states[::-1], bandwidth=1.0),
            "squared_cost_entropic_plans": rows}


def main():
    means = np.arange(N + 1) / N
    probabilities = np.array([comb(N, k) * P**k * (1 - P)**(N - k) for k in range(N + 1)])
    risk, alpha, readout = select_readout(means, probabilities)
    coupled = evaluate_null(means, probabilities, readout, independent_sources=False)
    split = evaluate_null(means, probabilities, readout, independent_sources=True)
    split_arms = split["arms"]
    np.testing.assert_allclose(split_arms["refit"]["H"], 0.0, atol=1e-12)
    np.testing.assert_allclose(split_arms["refit"]["unit_macro_rmse"], split_arms["zero"]["unit_macro_rmse"])
    report = {
        "experiment": "Exact finite-sample null for the archived R3 susceptibility estimator",
        "source_archives_sha256": ARCHIVES,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "design": {"bernoulli_p": P, "source_n_per_moment": N, "independent_endpoint_n": N,
                   "nominal_action": 1.0, "true_population_delta": 0.0, "alpha_grid": ALPHAS,
                   "scope": "Synthetic, one coordinate, one nominal condition and one common population law.",
                   "evaluation": "Exact probability-weighted risk of fresh units, including endpoint sampling noise.",
                   "independent_sources": "Two equal-size independent source samples supply covariance and baseline mean.",
                   "fits": "Squared-loss training integrates over the endpoint. Validation selects the lowest expected macro RMSE."},
        "oracle_delta_readout_selection": {"alpha": alpha, "unit_macro_rmse": risk},
        "shared_source_sample": coupled, "independent_source_samples": split,
        "two_point_transport": evaluate_transport(),
        "interpretation": "Sharing source observations creates a covariance signal under this null. The same-information KRR outperforms the coupled mechanism. Across unknown real populations the size of this effect requires measurement."}
    HERE.joinpath("exact_null_study.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
