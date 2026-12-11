"""Choose update weights exclusively from inner held-batch predictions."""
import json
from pathlib import Path
from statistics import mean
import sys


def summarize(data):
    lookup = {(tuple(row['train_batches']), row['batch'], row['seed'], row['task']): row['mse']
              for row in data['metrics']}
    assert len(lookup) == len(data['metrics']) == 54
    batches = tuple(data['batches'])
    seeds = (7, 17, 29)
    candidates = ('update_0.0', 'update_0.25', 'update_0.5', 'update_0.75', 'update_1.0')
    selected = []
    for held in batches:
        a, b = (x for x in batches if x != held)
        inner = [lookup[(fit,), val, seed, 'absolute'] for fit, val in [(a, b), (b, a)] for seed in seeds]
        scores = {key: mean(r[key] for r in inner) for key in candidates}
        best = min(candidates, key=scores.get)
        outcomes = {}
        for task in ('absolute', 'disjoint_delta'):
            outer = [lookup[(a, b), held, seed, task] for seed in seeds]
            assert all(abs(r['rollout'] - r['update_0.0']) < 1e-7 for r in outer)
            outcomes[task] = {key: mean(r[name] for r in outer) for key, name in (
                ('open', 'update_0.0'), ('equal', 'update_0.5'), ('replace', 'update_1.0'),
                ('calibrated', best), ('common', 'common'), ('persistence', 'persistence'))}
        selected.append(dict(batch=held, weight=float(best.rsplit('_', 1)[1]), inner_mse=scores, outer_mse=outcomes))
    return selected


if __name__ == '__main__':
    source, output = map(Path, sys.argv[1:])
    data = json.loads(source.read_text())
    output.write_text(json.dumps(dict(folds=summarize(data), metrics=data['metrics']), indent=2) + '\n')
