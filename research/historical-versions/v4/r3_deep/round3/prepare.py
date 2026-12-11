"""Build the fixed-panel Cuomo multi-stage replay archive."""
import argparse
import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(project, out):
    pilot_path = project / 'research/v4/r3_followup/observational/run.py'
    spec = importlib.util.spec_from_file_location('historical_pilot', pilot_path)
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
    base = project / 'datatset/Cuomo 2020'
    metadata, expression = base / 'cell_metadata_cols.tsv', base / 'log_normalised_counts.csv.zip'
    panel_path = project / 'research/phase4_r2/results/continuation/cuomo/data_receipt.json'
    panel = json.loads(panel_path.read_text(encoding='utf-8-sig'))
    genes = panel['measured_genes'][:256]
    hashes = {file.relative_to(project).as_posix(): pilot.sha256(file) for file in (metadata, expression, panel_path, pilot_path)}
    if any(hashes.get(path) != expected for path, expected in panel['input_sha256'].items()):
        raise ValueError('Input differs from the frozen panel receipt')
    ids, original, _ = pilot.read_metadata(metadata)
    original_keys = {(r['donor_id'], r['experiment_id']): (r['unit_id'], r['split']) for r in original}
    raw_groups = defaultdict(list)
    with metadata.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, delimiter='\t')
        header = next(reader)
        donor, experiment, stage = [header.index(x) + 1 for x in ('donor', 'experiment', 'day')]
        for i, row in enumerate(reader):
            if row[0] != ids[i]:
                raise ValueError('Cell order changed')
            key = row[donor], row[experiment]
            if key in original_keys:
                raw_groups[key + (int(row[stage][3:]),)].append(i)
    matrix, genes_in_archive = pilot.read_expression(expression, ids, genes)
    groups, cells, population = [], [], []
    for key, indices in sorted(raw_groups.items()):
        if len(indices) < 10:
            continue
        group = len(groups)
        unit, split = original_keys[key[:2]]
        groups.append({'population': group, 'line': original.index(next(r for r in original if (r['donor_id'], r['experiment_id']) == key[:2])),
                       'day': key[2], 'unit': unit, 'split': split, 'cells': len(indices)})
        cells.append(matrix[indices].astype(np.float32))
        population.extend([group] * len(indices))
    out.mkdir(parents=True, exist_ok=False)
    dest = out / 'cuomo.npz'
    np.savez_compressed(dest, x=np.concatenate(cells), population=np.array(population))
    pilot.write_json(out / 'cuomo.json', {'inputs': hashes, 'archive_sha256': pilot.sha256(dest),
                                         'genes': genes, 'archive_genes': genes_in_archive, 'populations': groups})
    print(len(population), 'cells in',len(groups),'populations')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    main(args.project.resolve(), args.out)
