"""Retrospective matched-control contrast replay on the fixed sci-Plex 3 archive."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def replay(path):
    with np.load(path, allow_pickle=False) as archive:
        labels = archive['well_labels']
        contrast = archive['observed'] - archive['reference']
        control_groups = archive['control_cell_groups']
        controls = archive['control_cells']
        source_hash = str(archive['archive_sha256'])
    line, replicate, plate, _, treatment, dose = labels.T
    condition = np.char.add(np.char.add(treatment, '|'), dose)
    keys = list(zip(line, replicate, condition))
    estimates = dict(zip(keys, contrast))
    if len(estimates) != len(labels) or len(np.unique(condition)) != 44:
        raise ValueError('Expected one well for each line, repeat and recorded condition')
    lines, repeats = np.unique(line), np.unique(replicate)
    arms = (
        'zero', 'cross_line_condition', 'cross_line_global',
        'cross_line_shrunken', 'other_repeat_same_line',
    )
    errors = {name: np.empty(len(labels)) for name in arms}
    shifts = np.empty(len(labels))
    rng = np.random.default_rng(514)
    sort_condition = np.unique(condition)
    weights = {}
    candidates = np.array([0., .25, .5, .75, 1.])
    for recipient in lines:
        donor_a, donor_b = lines[lines != recipient]
        for validation_repeat in repeats:
            train_repeat = repeats[repeats != validation_repeat].item()
            source = np.array([estimates[donor, train_repeat, q]
                               for donor in (donor_a, donor_b) for q in sort_condition])
            truth = np.array([estimates[donor, validation_repeat, q]
                              for donor in (donor_b, donor_a) for q in sort_condition])
            discrepancies = candidates[:, None, None] * source[None] - truth[None]
            donor_rmse = np.sqrt(np.mean(discrepancies**2, axis=2)).mean(1)
            weights[recipient, validation_repeat] = float(candidates[donor_rmse.argmin()])
    permutations = np.stack([rng.permutation(sort_condition) for _ in range(128)])
    shuffled = np.empty((len(permutations), len(labels)))
    for i, (recipient, repeat, query) in enumerate(keys):
        other_lines = lines[lines != recipient]
        other_repeat = repeats[repeats != repeat].item()
        rivals = [estimates[other, other_repeat, query] for other in other_lines]
        across = np.mean(rivals, axis=0)
        same_line = estimates[recipient, other_repeat, query]
        overall = contrast[(line != recipient) & (replicate == other_repeat)].mean(0)
        for name, prediction in zip(arms, [0, across, overall, weights[recipient, repeat]*across, same_line]):
            errors[name][i] = np.sqrt(np.mean((prediction-contrast[i])**2))
        shifts[i] = np.sqrt(np.mean((across-same_line)**2))
        j = int(np.searchsorted(sort_condition, query))
        for trial, permutation in enumerate(permutations):
            bad = np.mean([estimates[other, other_repeat, permutation[j]] for other in other_lines], axis=0)
            shuffled[trial, i] = np.sqrt(np.mean((bad-contrast[i])**2))
    scores = {name: {group: float(values[line == group].mean()) for group in lines} for name, values in errors.items()}
    by_repeat = {name: {f'{group}/{rep}': float(values[(line == group) & (replicate == rep)].mean())
                        for group in lines for rep in repeats} for name, values in errors.items()}
    controls_by_group = {}
    for row in np.unique(labels[:, :3], axis=0):
        x = controls[np.all(control_groups == row, axis=1)]
        key = '/'.join(row)
        if len(x) >= 2:
            order = rng.permutation(len(x))
            half = len(x)//2
            ctr = x[order[:half]].mean(0, dtype=np.float64) - x[order[half:2*half]].mean(0, dtype=np.float64)
            controls_by_group[key] = float(np.sqrt(np.mean(ctr**2)))
    return {
        'well_archive_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'upstream_data_sha256': source_hash,
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'numpy': np.__version__, 'conditions': len(sort_condition), 'wells': len(labels),
        'physical_cell_line_repeat_plate_groups': int(len(np.unique(labels[:, :3], axis=0))),
        'cell_lines': len(lines), 'scores_by_line': scores, 'scores_by_line_repeat': by_repeat,
        'macro': {name: float(np.mean(list(values.values()))) for name, values in scores.items()},
        'shrinkage_weights_donor_only': {'/'.join(key): value for key, value in weights.items()},
        'across_minus_within_rms_by_line': {group: float(shifts[line == group].mean()) for group in lines},
        'condition_shuffle_macro_quantiles': np.quantile(shuffled.mean(1), [.025, .5, .975]).tolist(),
        'split_control_reference_rms_quantiles': np.quantile(list(controls_by_group.values()), [.1, .5, .9]).tolist(),
        'paired_line_improvements_over_zero': {group: scores['zero'][group] - scores['cross_line_condition'][group] for group in lines},
    }


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=here.parents[1]/'v4/r3_deep/round4/wells.npz')
    parser.add_argument('--out', type=Path, default=here/'intervention_replay.json')
    args = parser.parse_args()
    result = replay(args.data)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['macro'])
