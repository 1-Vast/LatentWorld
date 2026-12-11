"""Count directly assigned serial wells without reading expression values."""
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd


def column(root, path, key=None):
    with h5py.File(root / path) as source:
        node = source[key] if key else source
        if isinstance(node, h5py.Group) and 'value' in node:
            node = node['value']
        if isinstance(node, h5py.Dataset):
            return node.asstr()[:] if node.dtype.kind in 'OSU' else node[:]
        codes = node['codes'][:]
        categories = node['categories']
        labels = categories.asstr()[:] if categories.dtype.kind in 'OSU' else categories[:].astype(str)
        values = np.full(codes.shape, '', dtype=object)
        present = codes >= 0
        values[present] = labels[codes[present]]
        return values


def audit(root):
    fields = {'clone': 'clone_exp_id', 'well': 'well_id', 'experiment': 'exp_id',
              'condition': 'condition', 'status': 'matching_status', 'donor': 'vireo_donor'}
    frame = pd.DataFrame({name: column(root, f'{key}.h5').astype(str) for name, key in fields.items()})
    frame['day'] = pd.to_numeric(column(root, 'observation-metadata.h5', 'obs/sample_day_as_int'), errors='coerce')
    frame.loc[frame.day < 0, 'day'] = np.nan
    matched = frame.loc[frame.status.eq('matched to well')].copy()
    for key in ('clone', 'well', 'experiment', 'condition'):
        matched = matched.loc[~matched[key].str.lower().isin({'', 'none', 'nan', 'unassigned', 'unknown', '-1'})]
    matched['physical_well'] = matched.experiment + '|' + matched.well
    well_ids = matched.groupby('physical_well').clone.nunique()
    clone_keys = matched.groupby('clone')[['physical_well', 'condition']].nunique()
    matched = matched[matched.physical_well.isin(well_ids.index[well_ids == 1]) &
                      matched.clone.isin(clone_keys.index[(clone_keys == 1).all(axis=1)])]
    result = []
    for exp, cells in matched.groupby('experiment'):
        dates = cells.groupby('physical_well').day.nunique()
        day_counts = dates.value_counts().sort_index()
        certain = cells.loc[cells.day.notna() & ~cells.donor.str.lower().isin({'', 'none', 'nan', 'unassigned', 'unknown', '-1'})]
        donor_counts = certain.groupby('physical_well').donor.nunique()
        donor_days = certain.groupby('physical_well').day.nunique()
        complete = dates.index[dates >= 3]
        result.append(dict(experiment=exp, assigned_cells=int(len(cells)), wells=int(len(dates)),
                           directly_assigned_days=sorted(cells.day.dropna().unique().astype(int).tolist()),
                           wells_by_distinct_days={str(k): int(v) for k, v in day_counts.items()},
                           directly_assigned_3day_wells=int(len(complete)),
                           three_days_and_one_local_donor=int(sum(donor_counts.get(key, 0) == 1 and
                                                                  donor_days.get(key, 0) == dates[key] for key in complete)),
                           already_used_for_historical_three_day=exp in {'4', '5', '6'}))
    return dict(archive_rows=len(frame), scope='direct well assignment; no transcriptome scoring', experiments=result)


if __name__ == '__main__':
    source, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(audit(source), indent=2) + '\n')
