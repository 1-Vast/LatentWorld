"""Inspect Figure 3b culture identifiers and exact cell duplication, without fitting outcomes."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

from openpyxl import load_workbook


def sheet_rows(sheet, required):
    rows = iter(sheet.values)
    partial = None
    for i, row in enumerate(rows, start=1):
        names = [str(v).strip() if v is not None else '' for v in row]
        if required.issubset(names):
            return names, i, rows
        if required.intersection(names):
            partial = names if partial is None else [old or new for old, new in zip(partial, names)]
            if required.issubset(partial):
                return partial, i, rows
        if i >= 12:
            break
    raise ValueError(f'{sheet.title}: missing header fields {sorted(required)}')


def group_key(data):
    match = re.fullmatch(r'Dataset\s+(\d+)', str(data['dataset_identifier']).strip(), re.I)
    if match is None:
        return None
    return int(match[1]), int(data['sample_identifier'])


def signature(parts):
    return hashlib.sha256(repr(tuple(parts)).encode('utf-8')).digest()


def overlap(cells):
    pairs = []
    for a, b in combinations(sorted(cells), 2):
        if a[0] == b[0]:
            continue
        ca, cb = cells[a], cells[b]
        shared = sum((ca & cb).values())
        na, nb = sum(ca.values()), sum(cb.values())
        if shared >= 5 and shared >= min(na, nb) / 2:
            pairs.append({'groups': [a, b], 'rows': [na, nb], 'shared': shared})
    return pairs


def audit(path):
    wb = load_workbook(path, read_only=True, data_only=True)
    raw_names, raw_header, raw = sheet_rows(wb['Figure 3b'], {'dataset_identifier', 'sample_identifier'})
    summary_names, summary_header, summary = sheet_rows(wb['Figure 3b summary'], {'dataset_identifier', 'sample_identifier'})
    labels = {'file_id', 'sample_identifier', 'dataset_identifier', 'exp_id', 'experiment', ''}
    obs_names = [k for k in raw_names if k.lower() not in labels]
    geom_names = [k for k in obs_names if any(v in k.lower() for v in ['area', 'perimeter', 'centroid', 'coordinates', 'location']) and 'rna' not in k.lower()]
    counts = Counter()
    shapes = defaultdict(Counter)
    exp_ids = defaultdict(set)
    observations = defaultdict(Counter)
    geometries = defaultdict(Counter)
    for row in raw:
        data = dict(zip(raw_names, row))
        key = group_key(data)
        if key is None:
            continue
        counts[key] += 1
        shapes[key][str(data.get('Shape'))] += 1
        exp_ids[key].add(str(data.get('exp_id')))
        observations[key][signature(data[k] for k in obs_names)] += 1
        geometry = [data[k] for k in geom_names]
        if sum(v not in ('', None, 0) for v in geometry) >= 2:
            geometries[key][signature(geometry)] += 1
    summary_counts = Counter()
    for row in summary:
        key = group_key(dict(zip(summary_names, row)))
        if key is not None:
            summary_counts[key] += 1
    wb.close()
    groups = [{'dataset': k[0], 'sample': k[1], 'rows': counts[k], 'summary_rows': summary_counts[k],
               'shapes': dict(shapes[k]), 'exp_ids': sorted(exp_ids[k])[:8], 'n_exp_ids': len(exp_ids[k])}
              for k in sorted(set(counts) | set(summary_counts))]
    return {'workbook_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'raw_header_row': raw_header, 'summary_header_row': summary_header,
            'raw_columns': raw_names, 'summary_columns': summary_names, 'geometry_columns': geom_names,
            'groups': groups, 'duplicate_observations': overlap(observations),
            'duplicate_geometry': overlap(geometries)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit(args.workbook)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ['groups', 'duplicate_observations', 'duplicate_geometry']}))
    print('groups', len(result['groups']), 'observation matches', len(result['duplicate_observations']),
          'geometry matches', len(result['duplicate_geometry']))
    for ds in sorted({r['dataset'] for r in result['groups']}):
        members = [r for r in result['groups'] if r['dataset'] == ds]
        print(ds, 'rows', [m['rows'] for m in members], 'exp_ids', [m['exp_ids'][:1] for m in members])
    print('example overlaps', result['duplicate_observations'][:10], result['duplicate_geometry'][:4])
