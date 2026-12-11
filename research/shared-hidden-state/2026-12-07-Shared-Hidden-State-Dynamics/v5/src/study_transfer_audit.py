"""Check study-level support and reaggregate archived historical losses."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


def summarize(frozen, windows, root):
    assert sha256(frozen.read_bytes()).hexdigest() == '334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17'
    edges = {r['edge_index']: r for r in json.loads(frozen.read_text())['edges']}
    fit = next(r['paths'] for r in json.loads(windows.read_text())['fits'] if r['fraction'] == 1)
    prev = {(r['role'], r['trajectory_id'], r['target_id']): r for r in edges.values()}
    support = defaultdict(Counter)
    for edge in fit:
        second = edges[edge]
        first = prev[second['role'], second['trajectory_id'], second['source_id']]
        schedule = tuple(r[key] for r in (first, second) for key in ('source_time_hours', 'elapsed_hours'))
        support[second['background_id']][schedule] += 1
    results = []
    for arm in ('transfer_d0', 'transfer_b1', 'transfer_b2', 'joint_sequential', 'joint_interleaved'):
        data = defaultdict(list)
        with (root / arm / 'per_edge.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['fraction'] == 1 and row['transition'] == 'bptt' and row['role'] == 'historical_dev':
                    assert row['study'] == edges[row['edge']]['background_id']
                    data[row['study'], row['task']].append(row)
        for (study, task), items in sorted(data.items()):
            pair = Counter((r['seed'], r['culture'], r['trajectory']) for r in items)
            cult = Counter((seed, group) for seed, group, _ in pair)
            weights = [1 / (pair[r['seed'], r['culture'], r['trajectory']] * cult[r['seed'], r['culture']]) for r in items]
            rmse = {name: math.sqrt(sum(w * r['errors'][name] for w, r in zip(weights, items)) / sum(weights))
                    for name in ('common', 'observed', 'predicted', 'rollout')}
            results.append(dict(arm=arm, study=study, task=task, windows=len({r['edge'] for r in items}),
                                components=len({r['component'] for r in items}), rmse=rmse))
    return dict(support={key: [{'schedule_hours': s, 'windows': n} for s, n in sorted(count.items())]
                         for key, count in support.items()}, shared_numeric_schedules=len(set.intersection(
                             *(set(v) for v in support.values()))), metrics=results)


if __name__ == '__main__':
    frozen, windows, root, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(summarize(frozen, windows, root), indent=2) + '\n')
