"""Check source identity, observed mouse times and coverage for the P1040 rectangle."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr


SOURCE_SHA = '6be528f77238184d186736517af7e5ec926a3b9dadf039fcc395abb0aa4fa428'
HISTORIES = ('CT', 'Olaparib', 'Untreated')
ACTIONS = ('CT', 'Olaparib', 'Untreated')


def load_source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('P1040 source checksum mismatch')
    table = pyreadr.read_r(str(path))
    if len(table) != 1:
        raise ValueError(f'Unexpected RData entries {list(table)}')
    raw = next(iter(table.values()))
    # The released RData contains the author script's renamed Time (days) and Size (mm³).
    fields = ['Mouse', 'Previous_Treatment', 'Previous_Sampling', 'Cohort', 'Group', 'Time', 'Size']
    data = raw[fields].rename(columns={'Time': 'Day', 'Size': 'Volume'}).copy()
    for key in fields[:5]:
        data[key] = data[key].astype('string').str.strip()
    for key in ['Day', 'Volume']:
        data[key] = pd.to_numeric(data[key], errors='coerce')
    assignments = data[['Mouse', 'Previous_Treatment', 'Previous_Sampling', 'Cohort']].drop_duplicates()
    if assignments['Mouse'].duplicated().any() or assignments['Mouse'].isna().any():
        raise ValueError('Mouse IDs do not uniquely identify treatment assignments')
    if len(raw) != 630 or len(assignments) != 61:
        raise ValueError('Mouse or observation count differs from the existing admission record')
    valid = data['Group'].notna() & data['Group'].ne('') & np.isfinite(data['Day'])
    valid &= np.isfinite(data['Volume']) & data['Volume'].gt(0)
    data = data.loc[valid].copy()
    support = {
        'sha256': SOURCE_SHA, 'columns': list(raw.columns), 'all_source_rows': len(raw),
        'source_time': 'Time (days from starting recipient treatment)', 'source_volume': 'Size (mm³)',
        'valid_rows': len(data), 'assigned_mice': len(assignments),
        'mouse_day_repeated_rows': int(data.duplicated(['Mouse', 'Day']).sum()),
        'previous_sampling_values': sorted(assignments['Previous_Sampling'].unique()),
        'all_days': sorted(float(t) for t in data['Day'].unique()),
        'all_assignments': [dict(history=h, sampling=s, suffix=a, n=int(n))
                            for (h, s, a), n in assignments.groupby(
                                ['Previous_Treatment', 'Previous_Sampling', 'Cohort']).size().items()],
    }
    return data, support


def post_treated(data):
    keep = data['Previous_Sampling'].eq('Post-treated') & data['Day'].between(0, 77)
    return data.loc[keep]


def coverage(data, support):
    frame = post_treated(data)
    sizes = frame.groupby(['Day', 'Previous_Treatment', 'Cohort'])['Mouse'].nunique()
    grid = {}
    for day in sorted(frame['Day'].unique()):
        grid[float(day)] = {f'{h}|{a}': int(sizes.get((day, h, a), 0))
                            for h, a in product(HISTORIES, ACTIONS)}
    full = [t for t, counts in grid.items() if min(counts.values()) >= 3]
    primary = [t for t, counts in grid.items() if 0 < t <= 42 and
               min(counts[f'{h}|{a}'] for h, a in product(HISTORIES[:2], ACTIONS[:2])) >= 3]
    support.update(post_treated_rows_on_regimen=len(frame), observed_mouse_counts=grid,
                   full_rectangle_days_min3=full, primary_day=max(primary, default=None))
    return support


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data, meta = load_source(args.source)
    args.output.write_text(json.dumps(coverage(data, meta), indent=2) + '\n', encoding='utf-8')
