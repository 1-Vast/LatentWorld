"""Retrospective lower bounds with frozen post-cut kernels and RNA decoder."""

import argparse
import json
from pathlib import Path

import numpy as np

from fit import stochastic_fit


def projection(design, observed):
    initial = np.full((1, design.shape[0]), 1 / design.shape[0])

    def objective(weights):
        residual = weights @ design - observed
        return np.mean(residual ** 2), 2 * (design @ residual) / residual.size

    projected = stochastic_fit(initial, objective)[0]
    return float(np.sqrt(objective(projected)[0])), projected.tolist()


def bound(archive):
    kernels = archive["operators"]
    decoder = archive["decoder"][:, 64:]
    branches = (kernels[3:] - kernels[:3]) @ decoder
    actual = archive["actual"][:, 64:]
    delta = actual[3:] - actual[:3]
    design = branches.transpose(1, 0, 2).reshape(len(decoder), -1)
    observed = delta.ravel()
    minimum, weights = projection(design, observed)
    residual = observed - design[-1]
    affine = (design[:-1] - design[-1]).T
    fit = np.linalg.lstsq(affine, residual, rcond=1e-10)[0]
    affine_rmse = float(np.linalg.norm(residual - affine @ fit) / np.sqrt(residual.size))
    each = [projection(matrix, y)[0] for matrix, y in zip(branches, delta)]
    each_min = float(np.sqrt(np.mean(np.array(each) ** 2)))
    decoder_design = np.concatenate([-decoder, decoder], axis=0)
    decoded_risks = []
    for target in delta:
        def objective(flat):
            residual = flat @ decoder_design - target
            return np.mean(residual ** 2), 2 * (decoder_design @ residual) / residual.size

        weights_by_arm = stochastic_fit(np.full((2, len(decoder)), 1 / len(decoder)), objective)
        decoded_risks.append(objective(weights_by_arm.ravel())[0])
    decoder_only = float(np.sqrt(np.mean(decoded_risks)))
    linear_decoder = (decoder[1:] - decoder[0]).T
    residual_by_gene = delta.T - linear_decoder @ np.linalg.lstsq(linear_decoder, delta.T, rcond=1e-10)[0]
    decoder_span = float(np.sqrt(np.mean(residual_by_gene ** 2)))
    assert minimum >= each_min - 1e-8 and minimum >= affine_rmse - 1e-8
    assert each_min >= decoder_only - 1e-8 and decoder_only >= decoder_span - 1e-8
    for mode in ("no_order", "order", "strong_order", "cut_update"):
        forecast = archive[f"prediction_{mode}"][:, 64:]
        error = (forecast[3:] - forecast[:3]) - delta
        assert np.sqrt(np.mean(error ** 2)) >= minimum - 1e-8
    return {"one_cut_minimum": minimum, "cut_weights": weights, "affine_lower_bound": affine_rmse,
            "each_horizon_minimum": each, "separate_cut_minimum": each_min,
            "decoder_only_minimum": decoder_only, "decoder_span_lower_bound": decoder_span}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    results = {}
    for path in sorted(args.reference.glob("*_to_*.npz")):
        with np.load(path) as archive:
            results[path.stem] = bound(archive)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
