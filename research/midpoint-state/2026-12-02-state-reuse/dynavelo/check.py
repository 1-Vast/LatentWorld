"""Verify the released latent-time tables and four generic counterexamples."""

import csv
import hashlib
import io
import json
import math
import urllib.request
from fractions import Fraction
from itertools import product


REVISION = "0503dc0673fc206b5f3e1b2f426bb26b65440c16"
TABLE_HASHES = {
    "CtcfWT29": "b5a824a5c7f086f79a4480dcbdf8193a0c0922aaa5d3c430c08228ded23355a9",
    "Arid1aHetM3": "5303eb89a417ab9cf8c13a9d7317d573bf83b1ae47bd691032bb76029bdf7750",
    "CtcfHet30": "4be8b222b1a8faddb1cfb3f19c3a5fed929467636f8557367b73dbded12fe701",
}


def released_time_tables():
    tables = {}
    for sample, expected_hash in TABLE_HASHES.items():
        url = (
            "https://raw.githubusercontent.com/karbalayghareh/DynaVelo/"
            f"{REVISION}/files/{sample}_latent_time_dynavelo.csv"
        )
        with urllib.request.urlopen(url, timeout=20) as source:
            raw = source.read()
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == expected_hash, (sample, digest)
        reader = csv.reader(io.StringIO(raw.decode("utf-8")), delimiter="\t")
        assert next(reader) == ["", "latent_time"]
        rows = [(cell, float(time)) for cell, time in reader]
        scores = sorted(time for _, time in rows)
        n = len(scores)
        assert len({cell for cell, _ in rows}) == n
        assert len(set(scores)) == n
        assert all(math.isfinite(score) for score in scores)
        deviation = max(abs(score - i / (n - 1)) for i, score in enumerate(scores))
        assert deviation == 0.0

        midpoint = (n - 1) // 2
        last_retained_rank = 3 * (n - 1) // 4
        # Relative order is preserved. Compute the same rank-normalization on a subset.
        full_rank = Fraction(midpoint, n - 1)
        subset_rank = Fraction(midpoint, last_retained_rank)
        tables[sample] = {
            "sha256": digest,
            "cells": n,
            "distinct_ranks": len(set(scores)),
            "range": [scores[0], scores[-1]],
            "max_sorted_grid_residual": deviation,
            "early_subset_cells": last_retained_rank + 1,
            "same_cell_rank_full": float(full_rank),
            "same_cell_rank_early_subset": float(subset_rank),
        }
    return tables


def paired_snapshot_example():
    grid = set(product(range(8), repeat=2))
    clockwise = {(x, y): ((x + 1) % 8, (y + 1) % 8) for x, y in grid}
    counterclockwise = {(x, y): ((x + 1) % 8, (y - 1) % 8) for x, y in grid}
    assert set(clockwise.values()) == set(counterclockwise.values()) == grid
    first_channel_agreement = sum(clockwise[p][0] == counterclockwise[p][0] for p in grid)
    second_channel_agreement = sum(clockwise[p][1] == counterclockwise[p][1] for p in grid)
    assert (first_channel_agreement, second_channel_agreement) == (64, 0)
    return {
        "joint_states": len(grid),
        "joint_snapshot_total_variation_distance": 0,
        "first_channel_endpoint_agreement": first_channel_agreement / len(grid),
        "second_channel_endpoint_agreement": second_channel_agreement / len(grid),
    }


def endpoint_alias_example():
    frequencies = (1.0, 1.0 + math.tau)
    endpoints = [complex(math.cos(w), math.sin(w)) for w in frequencies]
    midpoints = [complex(math.cos(w / 2), math.sin(w / 2)) for w in frequencies]
    endpoint_gap = abs(endpoints[0] - endpoints[1])
    midpoint_gap = abs(midpoints[0] - midpoints[1])
    assert endpoint_gap < 1e-12
    assert math.isclose(midpoint_gap, 2.0)
    return {"unit_horizon_distance": endpoint_gap, "half_horizon_distance": midpoint_gap}


def velocity(observed_input, integration_time):
    current_z = observed_input * math.exp(integration_time)
    return 2 * current_z ** 2


def jacobian_example():
    q = 0.5
    decoder_jacobian = 2 * q * math.exp(q)
    fixed_time = 4 * q * math.exp(2 * q)
    full = fixed_time + 4 * q ** 2 * math.exp(2 * q)
    base = velocity(q, q)
    reaches = {}
    for step in (1e-4, 0.1):
        shifted = velocity(q + step, q + step)
        reaches[str(step)] = (shifted - base) / step
    assert math.isclose(reaches["0.0001"], full, rel_tol=1e-3)
    assert reaches["0.1"] > 1.25 * full
    return {
        "decoder_jacobian": decoder_jacobian,
        "velocity": base,
        "input_to_velocity_fixed_time": fixed_time,
        "input_to_velocity_with_inferred_time": full,
        "one_sided_difference": reaches,
    }


def state_reuse_example():
    states = [(0.0, -1.0), (0.0, 1.0)]
    two_steps = [(q + drift) + drift for q, drift in states]
    unbroken = [q + 2 * drift for q, drift in states]
    assert two_steps == unbroken

    # These two predictive states may have the same current readout and the
    # same full-state mean. Their distributions imply different continuations.
    deterministic_posterior = [(0.0, 0.0)]
    q_forecast = sum(unbroken) / len(unbroken)
    full_state_mean_forecast = [
        q + 2 * drift for q, drift in deterministic_posterior
    ][0]
    mean_squared_error = sum((q - q_forecast) ** 2 for q in unbroken) / len(unbroken)
    assert q_forecast == full_state_mean_forecast == 0.0
    assert mean_squared_error == 4.0
    return {
        "two_step_vs_unbroken_max_gap": max(abs(a - b) for a, b in zip(two_steps, unbroken)),
        "true_future_readouts": unbroken,
        "posterior_mean_point_forecast": q_forecast,
        "readout_only_minimum_mean_squared_error": mean_squared_error,
        "multimodal_future_variance": mean_squared_error,
        "deterministic_mean_state_future_variance": 0.0,
    }


if __name__ == "__main__":
    results = {
        "revision": REVISION,
        "round_1_paired_snapshot": paired_snapshot_example(),
        "round_2_author_fitted_time_tables": released_time_tables(),
        "round_3_fixed_endpoint": endpoint_alias_example(),
        "round_4_distinct_jacobians": jacobian_example(),
        "round_5_state_reuse": state_reuse_example(),
    }
    print(json.dumps(results, indent=2))
