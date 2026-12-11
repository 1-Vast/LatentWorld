"""Recompute the paired comparisons and attribute free-filter error by mean drift."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


def main(args):
    fit_and_scores = json.loads((args.evidence / 'result.json').read_text())
    path = args.evidence / 'unit_scores.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == fit_and_scores['sha256']
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == fit_and_scores['rows'] == 12096
    grouped = defaultdict(dict)
    for row in rows:
        key = tuple(row[name] for name in ('seed', 'family', 'section', 'horizon', 'scenario'))
        assert row['arm'] not in grouped[key]
        grouped[key][row['arm']] = row
    assert len(grouped) == 144 * 4 * 3 and all(len(arms) == 7 for arms in grouped.values())
    summary = []
    for horizon in ('1', '2', '4', '8'):
        graphs = [arms for key, arms in grouped.items() if key[-2:] == (horizon, 'shared')]
        assert len(graphs) == 144
        arms = {'local_diffusion': [], 'transferred_diffusion': [], 'free_polynomial': []}
        wins = defaultdict(int)
        for graph in graphs:
            for arm in arms:
                arms[arm].append(float(graph[arm]['rmse']))
            for arm in ('free_polynomial', 'shuffled_refit', 'composition'):
                if float(graph['transferred_diffusion']['rmse']) < float(graph[arm]['rmse']):
                    wins[arm] += 1
        free = [g['free_polynomial'] for g in graphs]
        clean_squared = mean(float(r['clean_rmse']) ** 2 for r in free)
        drift_squared = mean(float(r['mean_drift']) ** 2 for r in free)
        summary.append(dict(horizon=int(horizon), graph_count=len(graphs),
                            rmse={name: mean(values) for name, values in arms.items()},
                            transferred_win_counts=dict(wins),
                            free_clean_rms_over_graphs=clean_squared ** .5,
                            free_mean_drift_rms_over_graphs=drift_squared ** .5,
                            free_centered_clean_rms_over_graphs=max(0., clean_squared - drift_squared) ** .5,
                            free_drift_share_of_clean_squared_error=drift_squared / clean_squared))
    gains = []
    for record in fit_and_scores['fit_records']:
        intercept, identity, one_hop, two_hop = record['free_polynomial']
        gains.append(dict(seed=record['seed'], family=record['family'], intercept=intercept,
                          uniform_gain=1 + identity + one_hop + two_hop))
    result = dict(input_csv_sha256=fit_and_scores['sha256'], summary=summary,
                  fitted_uniform_eigenmode=gains)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
