"""Three synthetic studies of graph priors with anonymous spatial endpoints."""
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


HERE = Path(__file__).resolve().parent
SEEDS = (2406, 3812, 5703, 8140)
TRUE_KAPPA = 0.50
REGIONS = 4
TRAIN_SHAPES = ((12, 12), (16, 12))
TEST_SHAPES = ((8, 10), (12, 16), (16, 14), (20, 10))
ANCHOR_SHIFTS = np.arange(-2, 3)


def make_scene(rng, shape, offsets, kappa):
    x, y = np.indices(shape)
    node = np.arange(x.size).reshape(shape)
    neighbors = np.column_stack([
        np.roll(node, shift=offset, axis=(0, 1)).ravel() for offset in offsets
    ])
    region = (REGIONS * x // shape[0]).ravel()
    phase = rng.uniform(0, 2 * np.pi)
    source = (0.7 * np.sin(2 * np.pi * (x / shape[0]) + phase)
              + 0.5 * np.cos(2 * np.pi * (y / shape[1]) + phase)
              + 0.7 * rng.normal(size=shape)).ravel()

    # A graph isomorphism that preserves every node's degree, region membership
    # and the region-by-region edge counts while disrupting node-level geometry.
    permutation = np.concatenate([
        rng.permutation(np.flatnonzero(region == index))
        for index in range(REGIONS)
    ])
    inverse = np.argsort(permutation)
    rewired = inverse[neighbors[permutation]]
    assert np.array_equal(region[permutation], region)
    for neighborhood in (neighbors, rewired):
        np.testing.assert_array_equal(np.bincount(neighborhood.ravel()), 4)
    np.testing.assert_array_equal(
        np.bincount((REGIONS * region[:, None] + region[neighbors]).ravel()),
        np.bincount((REGIONS * region[:, None] + region[rewired]).ravel()),
    )
    local = source[neighbors].mean(axis=1) - source
    placebo = source[rewired].mean(axis=1) - source
    np.testing.assert_allclose(local.sum(), 0, atol=1e-10)
    signal = source + kappa * local
    noise = rng.normal(scale=0.10, size=source.size)
    return dict(source=source, local=local, placebo=placebo,
                region=region, shape=shape, signal=signal,
                paired=signal + noise, x=x.ravel())


def fit_scalar(predictors, residuals):
    design = np.concatenate(predictors)
    outcome = np.concatenate(residuals)
    return float(np.clip(design @ outcome / (design @ design), 0, 1))


def region_mean(values, region):
    return np.bincount(region, weights=values, minlength=REGIONS) / np.bincount(region, minlength=REGIONS)


def sample_endpoint(rng, scene):
    rows = np.concatenate([
        rng.choice(np.flatnonzero(scene['region'] == index), size=100, replace=True)
        for index in range(REGIONS)
    ])
    rows = rng.permutation(rows)
    return scene['x'][rows], scene['signal'][rows] + rng.normal(scale=0.10, size=len(rows))


def rmse(predictions, truth):
    return float(np.sqrt(np.mean((predictions - truth) ** 2)))


def energy(a, b):
    a, b = a[:, None], b[:, None]
    return float(2 * cdist(a, b).mean() - cdist(a, a).mean() - cdist(b, b).mean())


def paired_round(training, heldout):
    residual = [scene['paired'] - scene['source'] for scene in training]
    result = {}
    for label in ('local', 'placebo', 'persistence'):
        strength = 0 if label == 'persistence' else fit_scalar(
            [scene[label] for scene in training], residual
        )
        errors = [
            rmse(scene['source'] + strength * scene.get(label, 0), scene['paired'])
            for scene in heldout
        ]
        result[label] = dict(kappa=strength, mean_holdout_rmse=float(np.mean(errors)))
    return result


def unpaired_round(rng, training, heldout):
    samples = [sample_endpoint(rng, scene) for scene in training]
    residual = [
        region_mean(endpoint, position * REGIONS // scene['shape'][0])
        - region_mean(scene['source'], scene['region'])
        for scene, (position, endpoint) in zip(training, samples)
    ]
    held_samples = [sample_endpoint(rng, scene) for scene in heldout]
    results = {}
    for label in ('local', 'placebo', 'persistence'):
        strength = 0 if label == 'persistence' else fit_scalar(
            [region_mean(scene[label], scene['region']) for scene in training], residual
        )
        local_errors, observable_errors, pooled_errors = [], [], []
        for scene, (position, endpoint) in zip(heldout, held_samples):
            prediction = scene['source'] + strength * scene.get(label, 0)
            predicted_means = region_mean(prediction, scene['region'])
            oracle = region_mean(scene['signal'], scene['region'])
            observed = region_mean(endpoint, position * REGIONS // scene['shape'][0])
            local_errors.append(rmse(predicted_means, oracle))
            observable_errors.append(rmse(predicted_means, observed))
            pooled_errors.append(energy(prediction, endpoint))
        results[label] = dict(kappa=strength,
                              regional_rmse_to_generator=float(np.mean(local_errors)),
                              regional_rmse_to_unordered_samples=float(np.mean(observable_errors)),
                              pooled_energy_to_unordered_samples=float(np.mean(pooled_errors)))

    # The endpoints and initial states are equidistributed under both couplings.
    # Expression OT ranks persistence first even for the equally observable flip.
    source = np.array([-1., 1.])
    flipped = -source
    rows, columns = linear_sum_assignment((source[:, None] - flipped[None, :]) ** 2)
    assert np.isclose(energy(source, flipped), 0)
    assert np.array_equal(columns, [1, 0])
    return results, {
        'all_node_means_preserved_by_graph_operator': True,
        'two_point_same_marginal_energy': energy(source, flipped),
        'two_point_ot_quadratic_cost': float(np.mean((source[rows] - flipped[columns]) ** 2)),
        'two_point_flip_truth_quadratic_cost': float(np.mean((source - flipped) ** 2)),
        'two_point_possible_conditional_mean_at_source_minus_one': [-1., 1.],
    }


def registration_round(rng, heldout, strength):
    rows = []
    for scene in heldout:
        period = scene['shape'][0]
        shift = int(rng.choice([-2, -1, 1, 2]))
        positions, endpoint = sample_endpoint(rng, scene)
        reported = (positions + shift) % period
        candidate_means = np.stack([
            region_mean(endpoint, ((reported - offset) % period) * REGIONS // period)
            for offset in ANCHOR_SHIFTS
        ])
        oracle = candidate_means[np.flatnonzero(ANCHOR_SHIFTS == shift)[0]]
        reported_means = candidate_means[np.flatnonzero(ANCHOR_SHIFTS == 0)[0]]
        # Two independent coordinate fiducials yield quantized displacements.
        # The noise is deliberately substantial, so even the calibrated rule can fail.
        anchor_measurements = shift + rng.normal(scale=.6, size=2)
        discrepancy = np.abs(ANCHOR_SHIFTS - anchor_measurements.mean())
        best = int(np.argmin(discrepancy))
        modeled = region_mean(scene['source'] + strength * scene['local'], scene['region'])
        generator = region_mean(scene['signal'], scene['region'])
        loose_low, loose_high = candidate_means.min(axis=0), candidate_means.max(axis=0)
        loose_cover = (loose_low <= oracle) & (oracle <= loose_high)
        row = dict(
            shifted_rmse_to_aligned_sample=rmse(reported_means, oracle),
            anchored_rmse_to_aligned_sample=rmse(candidate_means[best], oracle),
            graph_rmse_to_aligned_sample=rmse(modeled, oracle),
            aligned_sample_rmse_to_generator=rmse(oracle, generator),
            all_shifts_coordinate_width=float(np.mean(loose_high - loose_low)),
            all_shifts_coordinate_coverage=float(np.mean(loose_cover)),
        )
        for radius in (0.75, 1.5):
            supported = discrepancy <= radius
            if not supported.any():
                supported[:] = True
            calibrated = candidate_means[supported]
            low, high = calibrated.min(axis=0), calibrated.max(axis=0)
            row[f'anchor_radius_{radius}'] = dict(
                coordinate_width=float(np.mean(high - low)),
                coordinate_coverage=float(np.mean((low <= oracle) & (oracle <= high))),
                true_shift_retained=float(supported[np.flatnonzero(ANCHOR_SHIFTS == shift)[0]]),
            )
        rows.append(row)
    return summarize(rows)


def experiment(seed):
    rng = np.random.default_rng(seed)
    cardinal = ((0, 1), (0, -1), (1, 0), (-1, 0))
    diagonal = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    training = [
        make_scene(rng, TRAIN_SHAPES[i % 2], cardinal, TRUE_KAPPA) for i in range(32)
    ]
    heldout = [
        make_scene(rng, TEST_SHAPES[i % 4], cardinal if i % 8 < 4 else diagonal, TRUE_KAPPA)
        for i in range(24)
    ]
    paired = paired_round(training, heldout)
    unpaired, ambiguity = unpaired_round(rng, training, heldout)
    registration = registration_round(rng, heldout, unpaired['local']['kappa'])
    null_training = [
        make_scene(rng, TRAIN_SHAPES[i % 2], cardinal, 0.) for i in range(32)
    ]
    null_heldout = [
        make_scene(rng, TEST_SHAPES[i % 4], cardinal if i % 8 < 4 else diagonal, 0.)
        for i in range(24)
    ]
    no_diffusion = paired_round(null_training, null_heldout)
    return dict(seed=seed, paired=paired, no_diffusion=no_diffusion,
                unpaired=unpaired, ambiguity=ambiguity, registration=registration)


def summarize(rows):
    output = {}
    for key, value in rows[0].items():
        if isinstance(value, dict):
            output[key] = summarize([row[key] for row in rows])
        elif isinstance(value, (float, int)) and not isinstance(value, bool):
            output[key] = float(np.mean([row[key] for row in rows]))
        else:
            output[key] = value
    return output


if __name__ == '__main__':
    runs = [experiment(seed) for seed in SEEDS]
    aggregate = summarize([{key: value for key, value in row.items() if key != 'seed'} for row in runs])
    receipt = dict(numpy=np.__version__, scipy=scipy.__version__,
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   training_shapes=TRAIN_SHAPES, test_shapes=TEST_SHAPES,
                   source_scenes_per_seed=32, heldout_scenes_per_seed=24,
                   kappa=TRUE_KAPPA, runs=runs, mean=aggregate)
    (HERE / 'result.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(json.dumps(aggregate, indent=2))
