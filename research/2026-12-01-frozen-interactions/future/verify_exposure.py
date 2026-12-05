"""Independently recompute E2 and E3, optionally checking the archived receipts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EXPOSURE = HERE.parent / 'exposure'
WELLS = HERE.parents[1] / '2026-12-01-supported-decisions/exposure/wells.npz'
CONTROLS = EXPOSURE / 'controls.npz'
RANK = 8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    with np.load(WELLS, allow_pickle=False) as data:
        labels, means, counts, genes, source_hash = (data[k] for k in ('labels', 'mean', 'count', 'genes', 'archive_sha256'))
    with np.load(CONTROLS, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['genes'], genes)
        np.testing.assert_array_equal(data['sha'], source_hash)
        control = dict(zip(data['rep'], data['cov'], strict=True))
    departure = {}
    for time, replicate, plate in sorted(set(map(tuple, labels[:, :3]))):
        same_plate = np.all(labels[:, :3] == [time, replicate, plate], axis=1)
        is_control = np.char.lower(labels[:, 4]) == 'control'
        reference = np.average(means[same_plate & is_control], axis=0, weights=counts[same_plate & is_control])
        for i in np.flatnonzero(same_plate & ~is_control):
            condition = (labels[i, 4], float(labels[i, 5]))
            key = (time, replicate, condition)
            if key in departure:
                raise ValueError('Nonunique time, repeat and condition')
            departure[key] = (means[i] - reference, plate)
    return departure, control


def top_basis(rows):
    return np.linalg.svd(rows, full_matrices=False)[2][:RANK].T


def feature_ridge(train, response, query, penalty):
    gram = train.T @ train
    coefficients = np.linalg.solve(gram + penalty*np.eye(gram.shape[0]), train.T@response)
    return query @ coefficients


def reduced_dynamic(train, response, query, penalty):
    left, singular, right = np.linalg.svd(train, full_matrices=False)
    weights = singular/np.sqrt(singular**2 + penalty)
    whitened = weights[:, None]*(left.T@response)
    response_basis = top_basis(whitened)
    coefficients = (right.T/np.sqrt(singular**2 + penalty)) @ whitened @ response_basis
    return ((query @ coefficients) @ response_basis.T)


def calculate_e2(early, late, drug, static):
    predicted = {arm: np.empty_like(early) for arm in ('static_in', 'early_in', 'dynamic_rrr')}
    for identity in sorted(set(drug)):
        hold = drug == identity
        train, response, query = early[~hold], late[~hold], early[hold]
        penalty = np.square(train).sum()/train.shape[1]
        early_basis = top_basis(train)
        predicted['static_in'][hold] = feature_ridge(train@static, response, query@static, penalty)
        predicted['early_in'][hold] = feature_ridge(train@early_basis, response, query@early_basis, penalty)
        predicted['dynamic_rrr'][hold] = reduced_dynamic(train, response, query, penalty)
    return predicted


def calculate_e3(early, late, drug, dose, static):
    predicted = {arm: np.empty_like(early) for arm in ('pairoff_match', 'pairoff_swap')}
    identities = sorted(set(drug))
    for index, condition in enumerate(identities):
        matched = np.flatnonzero(drug == condition)
        rival = identities[(index+1) % len(identities)]
        train = (drug != condition) & (drug != rival)
        centered_early, centered_late = early.copy(), late.copy()
        late_mean = np.empty_like(late)
        for quantity in sorted(set(dose)):
            at_dose = dose == quantity
            centered_early[at_dose] -= early[train & at_dose].mean(0)
            late_mean[at_dose] = late[train & at_dose].mean(0)
            centered_late[at_dose] -= late_mean[at_dose]
        swapped = [np.flatnonzero((drug == rival) & (dose == dose[j])).item() for j in matched]
        source = centered_early[train]
        target = centered_late[train]
        penalty = np.square(source).sum()/source.shape[1]
        for arm, idx in [('pairoff_match', matched), ('pairoff_swap', swapped)]:
            correction = feature_ridge(source@static, target, centered_early[idx]@static, penalty)
            predicted[arm][matched] = correction + late_mean[matched]
    return predicted


def rms(array):
    return np.sqrt(np.mean(array**2, axis=1))


def scores(truth, predicted, plate, dose, source, target, arm):
    rows = []
    for plate_id in sorted(set(plate)):
        use = plate == plate_id
        observed_cost, predicted_cost, dose_here = rms(truth[use]), rms(predicted[use]), dose[use]
        left, right = np.triu_indices(use.sum(), 1)
        real = observed_cost[left]-observed_cost[right]
        estimate = predicted_cost[left]-predicted_cost[right]
        concordances = np.where((np.abs(real) <= 1e-10) | (np.abs(estimate) <= 1e-10),
                                .5, (np.sign(real) == np.sign(estimate)).astype(float))
        finalists = np.abs(predicted_cost-predicted_cost.min()) <= 1e-10
        rows.append({'source': source, 'target': target, 'arm': arm, 'plate': plate_id,
                     'wells': int(use.sum()), 'rmse': float(rms(predicted[use]-truth[use]).mean()),
                     'within_dose': float(concordances[dose_here[left] == dose_here[right]].mean()),
                     'regret': float(observed_cost[finalists].mean()-observed_cost.min())})
    return rows


def independent():
    departure, controls = inputs()
    conditions = sorted({row[2] for row in departure
                         if all((time, rep, row[2]) in departure for time in ('24.0', '72.0') for rep in controls)})
    drug, dose = np.array([x[0] for x in conditions]), np.array([x[1] for x in conditions])
    output = {'inputs': {'wells.npz': sha(WELLS), 'controls.npz': sha(CONTROLS)},
              'conditions': len(conditions), 'drugs': len(set(drug)), 'code_sha256': sha(Path(__file__)),
              'e2': [], 'e3': [], 'prediction_sha256': {}}
    for source, target in [('rep1', 'rep2'), ('rep2', 'rep1')]:
        early, late, truth = [np.stack([departure[time, rep, item][0] for item in conditions])
                             for time, rep in [('24.0', source), ('72.0', source), ('72.0', target)]]
        plates = np.array([departure['72.0', target, item][1] for item in conditions])
        _, vectors = np.linalg.eigh(controls[source])
        static = vectors[:, -RANK:]
        predictions = [('e2', calculate_e2(early, late, drug, static)),
                       ('e3', calculate_e3(early, late, drug, dose, static))]
        for report, arms in predictions:
            for arm, prediction in arms.items():
                output['prediction_sha256'][f'{report}/{source}/{arm}'] = hashlib.sha256(prediction.tobytes()).hexdigest()
                output[report].extend(scores(truth, prediction, plates, dose, source, target, arm))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    args = parser.parse_args()
    independent_path = HERE/'exposure-independent.json'
    if not args.compare:
        independent_path.write_text(json.dumps(independent(), indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print(sha(independent_path))
        return
    independent_output = json.loads(independent_path.read_text(encoding='utf-8'))
    comparison = {'independent_receipt_sha256': sha(independent_path)}
    keys = ('source', 'target', 'plate', 'arm')
    for report in ('e2', 'e3'):
        archive = EXPOSURE/f'{report}.json'
        stored = json.loads(archive.read_text(encoding='utf-8'))
        assert stored['inputs'] == independent_output['inputs']
        published = {tuple(row[k] for k in keys): row for row in stored['plates']}
        differences = {metric: [] for metric in ('rmse', 'within_dose', 'regret')}
        for row in independent_output[report]:
            matched = published[tuple(row[k] for k in keys)]
            assert row['wells'] == matched['n']
            for metric in differences:
                differences[metric].append(abs(row[metric]-matched[metric]))
        maxima = {metric: max(values) for metric, values in differences.items()}
        np.testing.assert_allclose(list(maxima.values()), 0., atol=1e-10, rtol=0)
        comparison[report] = {'reference_receipt_sha256': sha(archive), 'plate_arm_rows': len(independent_output[report]),
                              'max_absolute_difference': maxima}
    (HERE/'exposure-comparison.json').write_text(json.dumps(comparison, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    main()
