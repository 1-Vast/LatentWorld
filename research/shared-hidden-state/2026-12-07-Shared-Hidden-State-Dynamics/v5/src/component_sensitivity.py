"""Paired physical-component sensitivity on the archived full-window BPTT replay."""
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


def summarize(path):
    strata = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row['fraction'] == 1 and row['transition'] == 'bptt':
            strata[row['role'], row['task'], row['component']].append(row)
    results = defaultdict(list)
    for (role, task, component), rows in sorted(strata.items()):
        pairs = Counter((r['seed'], r['culture'], r['trajectory']) for r in rows)
        assert {r['seed'] for r in rows} == {7, 17, 29}
        cultures = Counter((s, c) for s, c, _ in pairs)
        w = [1 / (pairs[r['seed'], r['culture'], r['trajectory']] * cultures[r['seed'], r['culture']]) for r in rows]
        error = {k: float(np.average([r['errors'][k] for r in rows], weights=w))
                 for k in ('common', 'observed', 'predicted', 'rollout', 'swapped')}
        results[role, task].append(dict(component=component, windows=len({r['edge'] for r in rows}), mse=error))
    summary = []
    for (role, task), groups in sorted(results.items()):
        comparisons = {}
        for first, second in [('observed', 'common'), ('predicted', 'common'), ('rollout', 'common'), ('observed', 'swapped')]:
            changes = np.array([g['mse'][first] - g['mse'][second] for g in groups])
            draws = np.array(list(product(changes, repeat=len(changes)))).mean(axis=1)
            loo = [(changes.sum() - value) / (len(groups) - 1) for value in changes]
            comparisons[f'{first}_minus_{second}'] = dict(
                mean=float(changes.mean()), lower_mse_components=int((changes < 0).sum()),
                leave_one_out_range=[min(loo), max(loo)],
                descriptive_resample_percentiles=np.quantile(draws, [.025, .975]).tolist())
        summary.append(dict(role=role, task=task, components=groups, comparisons=comparisons))
    return summary


if __name__ == '__main__':
    source, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(summarize(source), indent=2) + '\n')
