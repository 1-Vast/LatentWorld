"""Test matched historical populations against equal-budget current replicates."""
import argparse
import csv
import hashlib
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ARCHIVE_HASH = '4c963a13188567916594cfb4eba49994c4b7d3fc397eaf9f1b8c0ce0710af1c6'
MANIFEST_CONTENT_HASH = 'b455e463c9da361d1183b6777075fa170749f0dd9521e22fab543ed2f3d53f32'
TRIPLETS = ((0, 1, 3), (0, 1, 2), (1, 2, 3))
SEEDS = (7, 17, 29, 43, 71, 97, 113, 131)
ALPHAS = (0.1, 1.0, 10.0)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def load_archive(path):
    manifest = json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
    canonical = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
    if digest(path) != ARCHIVE_HASH or hashlib.sha256(canonical).hexdigest() != MANIFEST_CONTENT_HASH:
        raise ValueError('Expected the frozen four-stage Cuomo archive and population manifest.')
    with np.load(path, allow_pickle=False) as stored:
        expression = stored['x'].astype(np.float64) * np.log(2.0)
        population = stored['population']
    groups = manifest['populations']
    counts = np.bincount(population)
    np.testing.assert_array_equal(counts, [group['cells'] for group in groups])
    np.testing.assert_array_equal(np.arange(len(groups)), [group['population'] for group in groups])
    cells = np.split(expression[np.argsort(population, kind='stable')], np.cumsum(counts)[:-1])
    return groups, cells


def trajectories(groups, days):
    by_line = defaultdict(dict)
    for group in groups:
        by_line[group['line']][group['day']] = group
    samples = []
    for line, observed in sorted(by_line.items()):
        if all(day in observed for day in days):
            past, current, target = [observed[day] for day in days]
            assert len({(record['unit'], record['split']) for record in (past, current, target)}) == 1
            samples.append(dict(line=line, unit=current['unit'], split=current['split'],
                                past=past['population'], current=current['population'], target=target['population'],
                                block=min(32, current['cells'] // 2, past['cells'])))
    return samples


def sample_blocks(samples, cells, seed):
    current_a, current_b, past = [], [], []
    for record in samples:
        current, earlier = cells[record['current']], cells[record['past']]
        block = record['block']
        rng = np.random.default_rng([seed, record['past'], record['current']])
        selected = rng.choice(len(current), 2 * block, replace=False)
        history = rng.choice(len(earlier), block, replace=False)
        current_a.append(current[selected[:block]].mean(0))
        current_b.append(current[selected[block:]].mean(0))
        past.append(earlier[history].mean(0))
    return tuple(np.stack(part) for part in (current_a, current_b, past))


def gram(block, train):
    reference = block[train]
    standardized = (block - reference.mean(0)) / np.maximum(reference.std(0), 0.05)
    return standardized @ standardized[train].T / block.shape[1]


def forecast(current, replicate, past, train, test, targets_train, units):
    """Build and apply every head with source inputs and training endpoints only."""
    pooled = (current + replicate) / 2
    current_kernel, replicate_kernel, past_kernel, pooled_kernel = [
        gram(block, train) for block in (current, replicate, past, pooled)]
    layouts = {
        'current': (current_kernel, current),
        'pooled_current': (pooled_kernel, pooled),
        'two_current': ((current_kernel + replicate_kernel) / 2, current),
        'history': ((current_kernel + past_kernel) / 2, current),
    }
    wrong = test.copy()
    for unit in sorted(set(units[test])):
        positions = np.flatnonzero(units[test] == unit)
        wrong[positions] = np.roll(test[positions], 1)
    assert np.all(wrong != test)
    scrambled = (current_kernel[test] + past_kernel[wrong]) / 2
    baselines = {
        'persistence': current[test],
        'average_shift': current[test] + (targets_train - current[train]).mean(0),
        'endpoint_mean': np.broadcast_to(targets_train.mean(0), current[test].shape),
    }
    for name, prediction in baselines.items():
        yield name, 'baseline', None, prediction
    for name, (kernel, reference) in layouts.items():
        for head in ('absolute', 'source_reference'):
            offsets = reference if head == 'source_reference' else np.zeros_like(reference)
            outcome = targets_train - offsets[train]
            center = outcome.mean(0)
            for alpha in ALPHAS:
                weights = np.linalg.solve(kernel[train] + alpha * np.eye(len(train)), outcome - center)
                intercept = center + offsets[test]
                yield name, head, alpha, intercept + kernel[test] @ weights
                if name == 'history':
                    yield 'scrambled_history', head, alpha, intercept + scrambled @ weights


def summarize(rows):
    by_arm = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row['task'], row['input'], row['head'], row['alpha'])
        by_arm[key][row['unit']].append([row['mse'], row['rmse']])
    summary = []
    for (task, layout, head, alpha), grouped in by_arm.items():
        units = {}
        for unit, losses in sorted(grouped.items()):
            assert len(losses) == 6 * len(SEEDS)
            mse, rmse = np.mean(losses, axis=0)
            units[unit] = {'mse': float(mse), 'rmse': float(rmse)}
        summary.append(dict(task=task, input=layout, head=head, alpha=alpha, units=units,
                            mse=float(np.mean([v['mse'] for v in units.values()])),
                            rmse=float(np.mean([v['rmse'] for v in units.values()]))))
    return summary


def primary_decision(summary):
    arms = {row['input']: row for row in summary if row['task'] == '0_1_3'
            and row['head'] == 'source_reference' and row['alpha'] == 1.0}
    stronger = min(('pooled_current', 'two_current'), key=lambda name: arms[name]['rmse'])
    history = arms['history']
    reduction = 1 - history['rmse'] / arms[stronger]['rmse']
    wins = sum(history['units'][unit]['rmse'] < arms[stronger]['units'][unit]['rmse']
               for unit in history['units'])
    return dict(stronger_current=stronger, relative_rmse_reduction=reduction,
                improved_units=wins, scrambled_minus_history=arms['scrambled_history']['rmse'] - history['rmse'],
                meets_frozen_rule=bool(reduction >= 0.05 and wins >= 2
                                       and history['rmse'] < arms['scrambled_history']['rmse']))


def main(archive, out):
    groups, cells = load_archive(archive)
    all_rows, design = [], {}
    for days in TRIPLETS:
        task = '_'.join(map(str, days))
        samples = trajectories(groups, days)
        units = np.array([record['unit'] for record in samples])
        split = np.array([record['split'] for record in samples])
        train, test = np.flatnonzero(split == 'train'), np.flatnonzero(split == 'test')
        counts = dict(sorted(Counter(split.tolist()).items()))
        assert counts == {'test': 18, 'train': 65 if days == (1, 2, 3) else 62}
        assert not set(units[train]) & set(units[test]) and len(set(units[test])) == 3
        design[task] = dict(counts=counts, validation_complete=0, units=dict(sorted(Counter(units.tolist()).items())),
                            test_block_sizes=[samples[i]['block'] for i in test])
        y_train = np.stack([cells[samples[i]['target']].mean(0) for i in train])
        y_test = np.stack([cells[samples[i]['target']].mean(0) for i in test])
        for seed in SEEDS:
            current, replicate, past = sample_blocks(samples, cells, seed)
            for layout, head, alpha, pred in forecast(current, replicate, past, train, test, y_train, units):
                losses = np.mean((pred - y_test)**2, axis=1)
                for index, loss in zip(test, losses):
                    record = samples[index]
                    all_rows.append(dict(task=task, seed=seed, line=record['line'], unit=record['unit'],
                                         source_population=record['current'], past_population=record['past'],
                                         target_population=record['target'], cells_per_block=record['block'],
                                         input=layout, head=head, alpha=alpha, mse=float(loss),
                                         rmse=float(np.sqrt(loss))))
    summary = summarize(all_rows)
    assert len(all_rows) == 14256 and len(summary) == 99
    out.mkdir(parents=True, exist_ok=False)
    rows_file = out / 'unit_scores.csv'
    with rows_file.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=all_rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(all_rows)
    result = dict(archive_sha256=ARCHIVE_HASH, manifest_sha256=digest(archive.with_suffix('.json')),
                  manifest_content_sha256=MANIFEST_CONTENT_HASH, script_sha256=digest(Path(__file__)),
                  protocol_sha256=digest(Path(__file__).with_name('PROTOCOL.md')), scores_sha256=digest(rows_file),
                  numpy=np.__version__, python=platform.python_version(), seeds=SEEDS, alphas=ALPHAS,
                  design=design, score_rows=len(all_rows), summary=summary, primary=primary_decision(summary))
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result['primary']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.archive, args.out)
