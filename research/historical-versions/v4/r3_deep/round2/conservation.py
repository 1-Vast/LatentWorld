"""After the frozen comparison, test a mean-preserving two-hop rival."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from run import FAMILIES, RULES, SEEDS, fit, make_field, test_field, update


def conservative_fit(fields):
    designs, targets = [], []
    for field in fields:
        source = field.source
        one_hop = field.transition @ source
        two_hop = field.transition @ one_hop
        designs.append(np.column_stack((one_hop - source, two_hop - source)))
        targets.append(update(field, source, RULES['shared']) + field.noise[0] - source)
    weights, _, rank, _ = np.linalg.lstsq(np.concatenate(designs), np.concatenate(targets), rcond=None)
    assert rank == 2
    return np.array([0., -weights.sum(), weights[0], weights[1]])


def main(out):
    rows, fits = [], []
    for seed in SEEDS:
        train_seed, test_seed = np.random.SeedSequence(seed).spawn(2)
        train_rng = np.random.default_rng(train_seed)
        test_rng = np.random.default_rng(test_seed)
        fitted = {}
        for family in FAMILIES:
            fields = [make_field(train_rng, family, False) for _ in range(8)]
            fitted[family], _ = fit(fields)
            weights = conservative_fit(fields)
            fitted[family]['free'] = weights
            fits.append(dict(seed=seed, family=family, coefficients=weights.tolist()))
        for family, other in zip(FAMILIES, reversed(FAMILIES)):
            for section in range(12):
                field = make_field(test_rng, family, True)
                for row in test_field(field, fitted[family], fitted[other], seed, family, section):
                    if row['arm'] == 'free_polynomial':
                        row['arm'] = 'conservative_polynomial'
                        rows.append(row)
    metrics = ('rmse', 'clean_rmse', 'stratified_w2', 'edge_variation_error', 'mean_drift')
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['scenario'], row['horizon']].append(row)
    summary = [dict(scenario=scenario, horizon=horizon,
                    **{m: float(np.mean([row[m] for row in units])) for m in metrics})
               for (scenario, horizon), units in sorted(grouped.items())]
    assert len(rows) == 1728 and max(row['mean_drift'] for row in rows) < 1e-12
    out.mkdir(parents=True, exist_ok=False)
    path = out / 'unit_scores.csv'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(rows=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  fit_records=fits, summary=summary)
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
