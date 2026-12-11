from collections import Counter
import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np

root, output = map(Path, sys.argv[1:])
result = {}
for path in sorted((root / 'SpatialCorpus-110M').glob('*.h5ad')):
    with h5py.File(path, 'r') as data:
        obs = data['obs']
        fields = {}
        for first, second in (('x', 'y'), ('x_centroid', 'y_centroid')):
            x, y = obs[first][:], obs[second][:]
            finite = np.isfinite(x) & np.isfinite(y)
            fields[f'{first}/{second}'] = {'rows': len(x), 'finite_pairs': int(finite.sum()),
                                           'min': [float(x[finite].min()), float(y[finite].min())],
                                           'max': [float(x[finite].max()), float(y[finite].max())]}
        units = np.column_stack([obs[name]['codes'][:] for name in ('donor_id', 'library_key')])
        fields['donor_library_groups'] = len(np.unique(units[(units >= 0).all(1)], axis=0))
        result[path.name] = fields
with (root / 'Cuomo 2020/cell_metadata_cols.tsv').open(newline='') as source:
    reader = csv.reader(source, delimiter='\t')
    header = next(reader)
    first = next(reader)
    gap = len(first) - len(header)
    assert gap in (0, 1)
    if gap == 1:
        header.insert(0, '_row_id')
    day, donor, experiment = map(header.index, ('day','donor','experiment'))
    counters = {name: Counter() for name in ('day','donor','experiment')}
    from itertools import chain
    for row in chain([first], reader):
        assert len(row) == len(header)
        for name, idx in zip(counters, (day, donor, experiment)):
            counters[name][row[idx]] += 1
    result['Cuomo'] = {'header_leading_missing_fields': gap,
                       'rows': sum(counters['day'].values()), 'day': dict(counters['day']),
                       'donor_cardinality': len(counters['donor']), 'experiment_cardinality': len(counters['experiment'])}
with h5py.File(root / 'Jerber 2021/all_timepoints_subsampled.h5', 'r') as data:
    obs = data['obs']
    var = data['var']
    donor, pool, time = (obs[field] for field in ('donor_id', 'pool_id', 'time_point'))
    groups = np.unique(np.column_stack((donor, pool)), axis=0)
    parent = {}

    def find(entity):
        parent.setdefault(entity, entity)
        while parent[entity] != entity:
            entity = parent[entity]
        return entity

    for d, p in groups:
        if d >= 0 and p >= 0:
            parent[find(('donor', int(d)))] = find(('pool', int(p)))
    result['Jerber'] = {'shape_inferred_from_obs_var': [len(obs), len(var)],
                        'donors': len(np.unique(donor[donor >= 0])), 'pools': len(np.unique(pool[pool >= 0])),
                        'time_codes': len(np.unique(time[time >= 0])), 'donor_pool_edges': int(((groups >= 0).all(1)).sum()),
                        'donor_pool_components': len({find(entity) for entity in parent})}
output.write_text(json.dumps(result, indent=2) + '\n')
