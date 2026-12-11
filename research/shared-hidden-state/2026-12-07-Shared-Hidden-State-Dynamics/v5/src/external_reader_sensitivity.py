"""Summarize paired reader errors by held group and seed."""
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys


def evaluate(evidence):
    sources = {
        'S5': 'gse114412_external_s5',
        'S6': 'gse114412_external_s6',
        'cardiac': 'gse175634_pretrained',
        'Control': 'gse242524_held_donor',
        'FMB': 'gse242524_held_donor',
    }
    results = {}
    for name, filename in sources.items():
        source = evidence / (filename + '.json')
        content = source.read_bytes()
        archived = json.loads(content)
        rows = archived['metrics'] if 'metrics' in archived else next(
            arm['metrics'] for arm in archived['scores'][name] if arm['encoder'] == 'pretrained')
        tasks = {}
        for task in ('absolute', 'disjoint_delta'):
            fit = [row for row in rows if row['arm'] == 'bptt' and row['task'] == task]
            groups = {}
            for batch in sorted({row['batch'] for row in fit}):
                matched = [row for row in fit if row['batch'] == batch]
                paired = {row['seed']: row['mse']['predicted'] - row['mse']['observed'] for row in matched}
                assert len(matched) == 3 and set(paired) == {7, 17, 29}
                groups[batch] = dict(seed_delta_mse=paired, mean_delta_mse=mean(paired.values()))
            group_means = [item['mean_delta_mse'] for item in groups.values()]
            leave_one_out = [mean(group_means[:i] + group_means[i + 1:]) for i in range(len(group_means))]
            tasks[task] = dict(
                batches=groups, positive_batches=sum(value > 0 for value in group_means),
                mean_delta_mse=mean(group_means),
                leave_one_batch_out_range=[min(leave_one_out), max(leave_one_out)],
                seed_mean_delta_mse={seed: mean(item['seed_delta_mse'][seed] for item in groups.values())
                                     for seed in (7, 17, 29)},
            )
        results[name] = dict(path='evidence/' + source.name, sha256=hashlib.sha256(content).hexdigest(), task=tasks)
    return results


if __name__ == '__main__':
    evidence, output = map(Path, sys.argv[1:])
    output.write_bytes((json.dumps(evaluate(evidence), indent=2) + '\n').encode())
