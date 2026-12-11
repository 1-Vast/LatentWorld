"""Matched-budget physical-time rollout with a separately observed restart."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[2] / '2026-12-01-supported-decisions/future'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


sys.path.insert(0, str(PREVIOUS))
prior = module('wot_r8', PREVIOUS/'waddington.py')
r8 = module('wot_readers', PREVIOUS/'run.py')
TRAIN_DAYS = np.arange(0, 7., .5)
ORIGIN = 7.


def read_archive():
    receipts, in_panel = {}, {}
    with tarfile.open(prior.ARCHIVE) as archive:
        named = {}
        for member in archive:
            match = prior.PATTERN.fullmatch(member.name)
            if match:
                named[match[2], float(match[1])] = member
        learned = [('C1', day) for day in TRAIN_DAYS]
        future = [(series, day) for series in ('C1', 'C2') for day in (ORIGIN, ORIGIN+.5, ORIGIN+1)]
        frequency, genes = None, None
        for key in learned:
            axis, counts, _ = prior.sample(archive.extractfile(named[key]))
            if genes is None:
                genes = axis
                frequency = np.zeros(len(genes), dtype=np.int64)
            np.testing.assert_array_equal(genes, axis)
            frequency += np.bincount(counts.indices[counts.data > 0], minlength=len(genes))
        panel = np.lexsort((genes, -frequency))[:256]
        for key in learned+future:
            item = named[key]
            axis, counts, sha = prior.sample(archive.extractfile(item))
            np.testing.assert_array_equal(genes, axis)
            total = np.asarray(counts.sum(axis=1)).ravel()
            if (total <= 0).any():
                raise ValueError('Nonpositive library size')
            in_panel[key] = np.log1p(counts[:, panel].toarray()*(10000/total[:, None]))
            receipts[item.name] = {'input_sha256': sha, 'n_cells': len(total)}
    return in_panel, receipts, genes[panel]


def trained_reads(means):
    history = np.stack([means['C1', time] for time in TRAIN_DAYS])
    one_day_targets = history[2:]
    times = TRAIN_DAYS[:, None]

    def reader(inputs, query):
        return r8.supervised_reader(inputs, one_day_targets, np.atleast_2d(query), r8.rbf_kernel)[0]

    return (lambda q: reader(history[1:-1], q), lambda q: reader(history[:-2], q),
            lambda h: reader(times[2-h:len(times)-h], np.array([ORIGIN])))


def score(estimate, reference):
    return float(np.sqrt(np.mean((estimate-reference)**2)))


def aliquot(cells, seed):
    return cells[np.random.default_rng(seed).choice(len(cells), size=512, replace=False)].mean(0)


def n1_scores(sets):
    means = {key: cells.mean(0) for key, cells in sets.items()}
    poison = {key: (np.full_like(value, 1e8) if key[1] > ORIGIN else value) for key, value in means.items()}
    step, jump, clock = trained_reads(means)
    altered_step, altered_jump, altered_clock = trained_reads(poison)
    output = []
    for series in ('C1', 'C2'):
        for seed in prior.SEEDS:
            start = aliquot(sets[series, ORIGIN], seed)
            center = aliquot(sets[series, ORIGIN+.5], seed)
            predicted_center = step(start)
            predictions = {
                'half_day': {'one_step': predicted_center, 'clock': clock(1), 'persistence': start},
                'one_day': {'open_loop': step(predicted_center), 'restart': step(center),
                            'horizon_direct': jump(start), 'clock': clock(2),
                            'persistence': start},
            }
            checks = {
                'half_day': {'one_step': altered_step(start), 'clock': altered_clock(1), 'persistence': start},
                'one_day': {'open_loop': altered_step(altered_step(start)), 'restart': altered_step(center),
                            'horizon_direct': altered_jump(start), 'clock': altered_clock(2), 'persistence': start},
            }
            for name, target in [('half_day', ORIGIN+.5), ('one_day', ORIGIN+1)]:
                for arm, predicted in predictions[name].items():
                    np.testing.assert_array_equal(predicted, checks[name][arm])
                    output.append({'series': series, 'seed': seed, 'target_day': target, 'arm': arm,
                                   'rmse': score(predicted, means[series, target])})
    return output, {}


def n2_scores(sets):
    means = {key: cells.mean(0) for key, cells in sets.items()}
    withheld = {key: np.full_like(value, 1e8) if key[1] > ORIGIN else value for key, value in means.items()}
    step, _, _ = trained_reads(means)
    poison_step, _, _ = trained_reads(withheld)
    incoming = np.stack([means['C1', day] for day in TRAIN_DAYS[1:-1]])
    train_mean = incoming.mean(0)
    target_mean = np.stack([means['C1', day] for day in TRAIN_DAYS[2:]]).mean(0)
    training_scaled, _ = r8.centered(incoming, train_mean[None])
    training_pairs = np.linalg.norm(training_scaled[:, None] - training_scaled[None, :], axis=-1)
    bandwidth = float(np.median(training_pairs[np.triu_indices(len(incoming), 1)]))
    rows, diagnostic = [], []
    for series, other in [('C1', 'C2'), ('C2', 'C1')]:
        for seed in prior.SEEDS:
            start = aliquot(sets[series, ORIGIN], seed)
            middle = aliquot(sets[series, ORIGIN+.5], seed)
            swapped_start = aliquot(sets[other, ORIGIN], seed)
            swapped_middle = aliquot(sets[other, ORIGIN+.5], seed)

            def predict(model):
                first = model(start)
                return {
                    ORIGIN+.5: {'one_step': first, 'swapped_start': model(swapped_start),
                                'training_input_mean': model(train_mean), 'training_target_mean': target_mean},
                    ORIGIN+1: {'open_loop': model(first), 'restart': model(middle),
                               'swapped_start': model(model(swapped_start)), 'swapped_middle': model(swapped_middle),
                               'open_from_training_mean': model(model(train_mean)),
                               'restart_from_training_mean': model(train_mean), 'training_target_mean': target_mean},
                }

            predictions, altered = predict(step), predict(poison_step)
            for time, arms in predictions.items():
                for arm, value in arms.items():
                    np.testing.assert_array_equal(value, altered[time][arm])
                    rows.append({'series': series, 'seed': seed, 'target_day': time, 'arm': arm,
                                 'rmse': score(value, means[series, time])})
            first = predictions[ORIGIN+.5]['one_step']
            endpoints = predictions[ORIGIN+1]
            modeled_error = endpoints['open_loop'] - endpoints['restart']
            restart_error = endpoints['restart'] - means[series, ORIGIN+1]
            squared_error = float(np.mean(modeled_error**2))
            cross = float(2*np.mean(modeled_error*restart_error))
            mse_difference = float(np.mean((modeled_error+restart_error)**2-restart_error**2))
            np.testing.assert_allclose(squared_error+cross, mse_difference, atol=1e-12)
            _, scaled_queries = r8.centered(incoming, np.stack([first, middle]))
            nearest = np.linalg.norm(scaled_queries[:, None] - training_scaled[None, :], axis=-1).min(axis=1)
            diagnostic.append({'series': series, 'seed': seed, 'before_propagation_rmse': score(first, middle),
                               'after_propagation_rmse': float(np.sqrt(squared_error)),
                               'propagated_error_mse': squared_error, 'twice_error_alignment': cross,
                               'open_minus_restart_mse': mse_difference,
                               'predicted_midpoint_nearest_relative_distance': float(nearest[0]/bandwidth),
                               'measured_midpoint_nearest_relative_distance': float(nearest[1]/bandwidth)})
    return rows, {'per_seed': diagnostic}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=EXPERIMENTS)
    args = parser.parse_args()
    sets, raw_members, genes = read_archive()
    rows, diagnostics = EXPERIMENTS[args.experiment](sets)
    summary = {}
    for series in ('C1', 'C2'):
        summary[series] = {}
        for time in (7.5, 8.):
            arms = {row['arm'] for row in rows if row['target_day'] == time}
            summary[series][str(time)] = {
                arm: float(np.mean([row['rmse'] for row in rows if (row['series'], row['target_day'], row['arm']) ==
                                    (series, time, arm)]))
                for arm in sorted(arms)
            }
    result = {'experiment': args.experiment, 'numpy_version': np.__version__,
              'known_training_target_days': TRAIN_DAYS[2:].tolist(), 'target_poison_checks': 'passed',
              'source_sha256': {str(path.relative_to(HERE.parents[2])): r8.digest(path)
                                for path in (Path(__file__), PREVIOUS/'run.py', PREVIOUS/'waddington.py')},
              'raw_members': raw_members, 'genes': [x.decode() for x in genes], 'summary': summary,
              'per_seed': rows, 'diagnostics': diagnostics}
    (HERE/f'{args.experiment}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


EXPERIMENTS = {'N1': n1_scores, 'N2': n2_scores}


if __name__ == '__main__':
    main()
