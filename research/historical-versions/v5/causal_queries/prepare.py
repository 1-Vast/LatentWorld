"""Reconstruct a small Cuomo panel from published log-normalized rows."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
ROOT = RESEARCH.parent
PRIOR = RESEARCH / 'v4/r3_followup/observational'
DATA = ROOT / 'datatset/Cuomo 2020'
spec = importlib.util.spec_from_file_location('cuomo_source', PRIOR / 'run.py')
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
summary = json.loads((PRIOR / 'evidence/observed_summary.json').read_text())
records = summary['records']
metadata = DATA / 'cell_metadata_cols.tsv'
archive = DATA / 'log_normalised_counts.csv.zip'
ids, checked_records, _ = source.read_metadata(metadata)
assert records == checked_records
lookup = {(r['donor_id'], r['experiment_id']): i for i, r in enumerate(records)}
assert len(lookup) == len(records)
indices = [[[] for day in range(4)] for r in records]
with metadata.open(encoding='utf-8-sig', newline='') as stream:
    rows = csv.reader(stream, delimiter='\t')
    header = next(rows)
    donor, experiment, day = [1 + header.index(k) for k in ('donor', 'experiment', 'day')]
    for i, row in enumerate(rows):
        key = row[donor], row[experiment]
        if key in lookup and row[day] in {'day0', 'day1', 'day2', 'day3'}:
            indices[lookup[key]][int(row[day][-1])].append(i)
counts = np.array([[len(group) for group in line] for line in indices])
print('Aligned groups and cells', len(records), counts.sum(axis=0), flush=True)
for day in (2, 3):
    field = 'source' if day == 2 else 'target'
    assert all(line[day] == r[f'{field}_cell_axis_indices'] for line, r in zip(indices, records))
expected = summary['inputs_sha256']
input_hashes = {path.name: source.sha256(path) for path in (metadata, archive)}
assert all(expected[f'datatset/Cuomo 2020/{name}'] == value for name, value in input_hashes.items())
expression, total = source.read_expression(archive, ids, summary['expression_genes'])
means = np.full((*counts.shape, expression.shape[1]), np.nan)
for i, line in enumerate(indices):
    for day, group in enumerate(line):
        if group:
            means[i, day] = expression[group].mean(0) * np.log(2.0)
with np.load(PRIOR / 'evidence/observed_summary.npz', allow_pickle=False) as earlier:
    np.testing.assert_allclose(means[:, 2], earlier['source_rna_mean'], atol=1e-10)
    np.testing.assert_allclose(means[:, 3], earlier['target_rna_mean'], atol=1e-10)
np.savez_compressed(HERE / 'cuomo_means.npz', mean=means, cells=counts,
                    split=[r['split'] for r in records], unit=[r['unit_id'] for r in records],
                    experiment=[r['experiment_id'] for r in records],
                    gene=summary['expression_genes'], input_names=list(input_hashes),
                    input_sha256=list(input_hashes.values()))
print('Rebuilt published panel', total, means.shape, flush=True)
