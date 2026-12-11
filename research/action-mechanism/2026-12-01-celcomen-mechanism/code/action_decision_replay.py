"""Score frozen Round 4 predictions against a fixed same-plate decision cost."""

import argparse
import csv
import hashlib
import json
import platform
import re
from pathlib import Path

import numpy as np


STUDY = Path(__file__).resolve().parents[1]
PROTOCOL = STUDY / 'evidence/action-decision-protocol.md'
TIE = 1e-10
NEURAL_SEEDS = (7, 17, 29)
ARCHIVED = {
    'shared_scratch': NEURAL_SEEDS,
    'additive_latent': NEURAL_SEEDS,
    'additive_ridge': (0,),
    'condition_shift': (0,),
    'persistence': (0,),
}
METRICS = ('top1_regret', 'pairwise_concordance', 'same_dose_concordance')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rms(delta):
    return np.sqrt(np.mean(np.square(delta, dtype=np.float64), axis=-1))


def plate_metrics(observed, predicted, drug, dose):
    candidates = predicted <= predicted.min() + TIE
    regret = observed[candidates].mean() - observed.min()
    left, right = np.triu_indices(len(observed), k=1)
    truth = observed[left] - observed[right]
    forecast = predicted[left] - predicted[right]
    ties = (np.abs(truth) <= TIE) | (np.abs(forecast) <= TIE)
    concordance = np.where(ties, 0.5, np.sign(truth) == np.sign(forecast))
    matched = (dose[left] == dose[right]) & (drug[left] != drug[right])
    return {
        'top1_regret': float(regret),
        'pairwise_concordance': float(concordance.mean()),
        'same_dose_concordance': float(concordance[matched].mean()) if matched.any() else None,
        'candidate_pairs': len(left),
        'same_dose_pairs': int(matched.sum()),
    }


def average(rows):
    output = {}
    for metric in METRICS:
        values = [row[metric] for row in rows if row[metric] is not None]
        output[metric] = float(np.mean(values)) if values else None
    return output


def archive_scores(path):
    with path.open(encoding='utf-8', newline='') as handle:
        rows = csv.DictReader(handle)
        return {
            (row['line'], row['replicate'], row['plate'], row['well'], row['arm'], int(row['seed'])):
            float(row['rmse'])
            for row in rows if row['arm'] in ARCHIVED
        }


def replay(round4):
    pinned = dict(re.findall(r'^\| `([^`]+)` \| `([a-f0-9]{64})` \|$',
                             PROTOCOL.read_text(encoding='utf-8'), re.MULTILINE))
    digests = {name: sha256(round4 / name) for name in pinned}
    if len(pinned) != 4 or digests != pinned:
        raise ValueError('Round 4 input fingerprints differ from the frozen protocol')
    with np.load(round4 / 'wells.npz', allow_pickle=False) as wells:
        labels = wells['well_labels']
        reference = wells['reference']
        delta = wells['observed'] - reference
    if delta.shape != (264, 256) or len({tuple(label[:4]) for label in labels}) != len(labels):
        raise ValueError('Round 4 well dimensions or identities changed')
    costs = rms(delta)
    line, repeat, plate, _, drug, dose = labels.T
    conditions = list(zip(drug, dose))
    by_well = dict(zip(zip(line, repeat, conditions), costs, strict=True))
    if len(by_well) != len(labels):
        raise ValueError('Condition matching requires one well per line, repeat and condition')
    original = archive_scores(round4 / 'evidence/unit_scores.csv')
    rows, coverage, max_mapping_error = [], [], 0.
    with np.load(round4 / 'evidence/predictions.npz', allow_pickle=False) as predictions:
        for line_index, held in enumerate(np.unique(line), start=1):
            public_line = f'line_{line_index}'
            # Match Round 4 split_cases and the order used to write predictions.
            train = np.flatnonzero((line != held) & (repeat == 'rep1'))
            test = np.flatnonzero(line == held)
            if len(train) != 88 or len(test) != 88:
                raise ValueError('Round 4 split sizes changed')
            rankings = {}
            for arm, seeds in ARCHIVED.items():
                for seed in seeds:
                    predicted = predictions[f'{held}__{arm}__{seed}']
                    expected = np.array([original[(*labels[i, :4], arm, seed)] for i in test])
                    errors = rms(delta[test] - predicted)
                    np.testing.assert_allclose(errors, expected, rtol=0, atol=1e-12)
                    max_mapping_error = max(max_mapping_error, float(np.max(np.abs(errors - expected))))
                    rankings[arm, seed] = rms(predicted)
            dose_mean = {level: costs[train[dose[train] == level]].mean() for level in np.unique(dose[train])}
            condition_mean = {}
            for candidate in {conditions[i] for i in test}:
                values = [costs[i] for i in train if conditions[i] == candidate]
                if len(values) != 2:
                    raise ValueError('Condition cost requires one training well from each line')
                condition_mean[candidate] = np.mean(values)
            rankings['direct_condition_cost', 0] = np.array([condition_mean[conditions[i]] for i in test])
            rankings['dose_only_cost', 0] = np.array([dose_mean[dose[i]] for i in test])
            alternate = {'rep1': 'rep2', 'rep2': 'rep1'}
            rankings['other_repeat_same_line', 0] = np.array([
                by_well[held, alternate[repeat[i]], conditions[i]] for i in test
            ])
            scores = {key: {'rep1': [], 'rep2': []} for key in rankings}
            plate_counts = []
            for rep, plate_id in sorted(set(zip(repeat[test], plate[test]))):
                local = np.flatnonzero((repeat[test] == rep) & (plate[test] == plate_id))
                idx = test[local]
                if len(local) < 2:
                    continue
                np.testing.assert_array_equal(reference[idx], np.broadcast_to(reference[idx[0]], reference[idx].shape))
                for key, predicted in rankings.items():
                    scores[key][rep].append(plate_metrics(costs[idx], predicted[local], drug[idx], dose[idx]))
                persistence = scores['persistence', 0][rep][-1]
                np.testing.assert_allclose(persistence['top1_regret'], costs[idx].mean() - costs[idx].min())
                if persistence['pairwise_concordance'] != 0.5 or persistence['same_dose_concordance'] not in (0.5, None):
                    raise AssertionError('Persistence must give neutral tie-aware ordering')
                plate_counts.append({
                    'repeat': rep, 'wells': len(idx), 'candidate_pairs': persistence['candidate_pairs'],
                    'same_dose_pairs': persistence['same_dose_pairs'],
                })
            for rep in ('all', 'rep1', 'rep2'):
                units = [unit for unit in plate_counts if rep == 'all' or unit['repeat'] == rep]
                coverage.append({
                    'line': public_line, 'repeat': rep, 'plates': len(units),
                    'plates_with_same_dose_pairs': sum(unit['same_dose_pairs'] > 0 for unit in units),
                    **{key: sum(unit[key] for unit in units)
                       for key in ('wells', 'candidate_pairs', 'same_dose_pairs')},
                })
                for (arm, seed), by_repeat in scores.items():
                    selected = by_repeat['rep1'] + by_repeat['rep2'] if rep == 'all' else by_repeat[rep]
                    rows.append(dict(line=public_line, repeat=rep, arm=arm, seed=seed, **average(selected)))
    return rows, coverage, max_mapping_error, len(original), digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round4', type=Path, default=STUDY.parent / 'v4/r3_deep/round4')
    parser.add_argument('--out', type=Path, default=STUDY / 'evidence')
    args = parser.parse_args()
    rows, coverage, mapping_error, verified, inputs = replay(args.round4)
    arms = sorted({row['arm'] for row in rows})
    repeats = ('all', 'rep1', 'rep2')
    lines = sorted({row['line'] for row in rows})
    fold_means = [
        dict(line=line, repeat=rep, arm=arm, seed='mean', **average([
            row for row in rows if (row['line'], row['repeat'], row['arm']) == (line, rep, arm)
        ])) for line in lines for rep in repeats for arm in arms
    ]
    result = {
        'input_sha256': inputs,
        'protocol_sha256': sha256(PROTOCOL),
        'script_sha256': sha256(Path(__file__)),
        'python_version': platform.python_version(),
        'numpy_version': np.__version__,
        'archived_rows_verified': verified,
        'max_archived_rmse_mapping_error': mapping_error,
        'coverage_by_line_and_repeat': coverage,
        'by_line_and_repeat': fold_means,
        'equal_line_macro_by_repeat': {
            rep: {arm: average([row for row in fold_means if (row['repeat'], row['arm']) == (rep, arm)])
                  for arm in arms}
            for rep in repeats
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'action-decision-folds.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(fold_means + rows)
    (args.out / 'action-decision-replay.json').write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8',
    )
    print(json.dumps(result['equal_line_macro_by_repeat'], indent=2))


if __name__ == '__main__':
    main()
