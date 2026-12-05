"""Recheck the Windows overwrite failure and archived paired evaluation results."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'results' / 'continuation'


def windows_overwrite():
    with TemporaryDirectory(prefix='lcw-overwrite-') as directory:
        path = Path(directory) / 'coords.npy'
        values = np.arange(16, dtype=np.float32)
        np.save(path, values)
        mapped = np.load(path, mmap_mode='r')
        try:
            np.save(path, values + 1)
        except OSError as error:
            failure = {'type': type(error).__name__, 'errno': error.errno}
        else:
            failure = None
        finally:
            del mapped
        np.save(path, values + 2)
        return {'numpy': np.__version__, 'overwrite_while_mapped': failure,
                'overwrite_after_release_matches': bool(np.array_equal(np.load(path), values + 2))}


def paired_summary(values):
    return {'units': len(values), 'lower': sum(x < 0 for x in values),
            'higher': sum(x > 0 for x in values), 'mean_delta': mean(values)}


def observed_probes():
    deltas = defaultdict(list)
    for path in sorted(RUNS.glob('r23_reactome_*/rows.csv')):
        scores = {}
        with path.open(newline='', encoding='utf-8') as handle:
            for row in csv.DictReader(handle):
                key = tuple(row[field] for field in ('study', 'axis', 'fold', 'stage_pair', 'seed', 'donor', 'group'))
                scores.setdefault(key, {})[row['arm']] = float(row['rmse'])
        for key, arms in scores.items():
            if 'reactome_biological_anchor_krr' in arms:
                study, axis, _, _, _, donor, _ = key
                deltas[study, axis, donor].append(arms['reactome_biological_anchor_krr'] - arms['RNA_krr'])
    axes = defaultdict(list)
    for (study, axis, _), scores in deltas.items():
        axes[f'{study}/{axis}'].append(mean(scores))
    return {axis: paired_summary(scores) for axis, scores in sorted(axes.items())}


def parse_replay():
    paired = defaultdict(dict)
    for path in sorted((RUNS / 'parse_generator_replay').glob('seed_*.json')):
        run = json.loads(path.read_text(encoding='utf-8'))
        for fold in run['folds']:
            for row in fold['rows']:
                paired[run['seed'], fold['fold'], row['donor'], row['repeat']][row['arm']] = row
    comparisons = (
        ('flow_vs_latent_empirical', 'flow', 'empirical'),
        ('flow_vs_mean_source', 'flow', 'flow_train_mean_source'),
        ('flow_vs_rna_empirical', 'flow', 'rna_mean_shift_empirical'),
    )
    result = {}
    for name, left, right in comparisons:
        by_donor = defaultdict(list)
        for (_, _, donor, _), arms in paired.items():
            by_donor[donor].append(arms[left]['energy'] - arms[right]['energy'])
        if len(by_donor) != 12 or any(len(rows) != 9 for rows in by_donor.values()):
            raise ValueError('Incomplete Parse donor pairs')
        result[name] = paired_summary([mean(rows) for rows in by_donor.values()])
    return result


if __name__ == '__main__':
    result = {'windows_overwrite': windows_overwrite(), 'observed_probes': observed_probes(),
              'parse_replay': parse_replay()}
    if len(result['observed_probes']) != 4:
        raise ValueError('Expected four observational split axes')
    print(json.dumps(result, indent=2, allow_nan=False))
