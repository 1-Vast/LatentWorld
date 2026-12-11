from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys

import h5py
import numpy as np


def dimensions(item):
    shape = item.shape if isinstance(item, h5py.Dataset) else item.attrs.get('shape')
    return list(map(int, shape)) if shape is not None else None


def encoding(item):
    return str(item.attrs.get('encoding-type', ''))


def field(item):
    if isinstance(item, h5py.Group):
        categories = item.get('categories')
        codes = item.get('codes')
        result = {'encoding': encoding(item)}
        if isinstance(categories, h5py.Dataset):
            result['cardinality'] = len(categories)
            result['missing'] = int(np.count_nonzero(codes[:] < 0)) if codes is not None else None
        return result
    if item.ndim != 1 or len(item) > 300000:
        return {'encoding': encoding(item), 'cardinality': None}
    values = item[:]
    return {'encoding': encoding(item), 'cardinality': len(np.unique(values))}


def audit(path):
    with h5py.File(path, 'r') as data:
        result = {'root': sorted(data), 'obs_fields': [], 'var_fields': []}
        for name in ('X', 'raw/X', 'obsm/spatial', 'raw.X', 'matrix'):
            if name in data:
                item = data[name]
                result[name] = {'shape': dimensions(item), 'encoding': encoding(item),
                                'dtype': str(item.dtype) if isinstance(item, h5py.Dataset)
                                else str(item['data'].dtype) if 'data' in item else None}
                if name == 'obsm/spatial' and isinstance(item, h5py.Dataset):
                    result[name]['rows_finite'] = int(np.isfinite(item[:]).all(axis=1).sum())
        for name in ('obs', 'var', 'layers', 'obsm', 'uns'):
            if name in data:
                if isinstance(data[name], h5py.Group):
                    result[name + '_fields'] = sorted(data[name])
                else:
                    result[name + '_fields'] = list(data[name].dtype.names or [])
        if 'obs' in data and isinstance(data['obs'], h5py.Group):
            result['group_fields'] = {
                key: field(item) for key, item in data['obs'].items()
                if any(token in key.lower() for token in ('donor', 'pool', 'sample', 'section', 'library', 'clone', 'time', 'stage', 'assay'))
            }
        return result


root, out = map(Path, sys.argv[1:])
results = []
for path in sorted(root.rglob('*')):
    if not path.is_file():
        continue
    record = {'path': str(path.relative_to(root)), 'bytes': path.stat().st_size}
    try:
        if path.suffix in {'.h5ad', '.h5'}:
            record.update(audit(path))
        elif path.name.endswith('.h5ad.gz'):
            with gzip.open(path, 'rb') as stream:
                record['hdf5_signature'] = stream.read(8).hex()
            record['status'] = 'gzip payload signature only'
        elif path.suffix == '.part':
            record['status'] = 'partial file excluded'
        elif path.name == 'cell_metadata_cols.tsv':
            with path.open() as stream:
                rows = csv.DictReader(stream, delimiter='\t')
                columns = [key for key in rows.fieldnames if any(k in key.lower() for k in ('donor', 'line', 'pool', 'stage', 'day', 'experiment'))]
                groups = {key: Counter() for key in columns}
                for row in rows:
                    for key in columns:
                        groups[key][row[key]] += 1
            record.update(fields=rows.fieldnames, cardinality={key: len(values) for key, values in groups.items()})
    except (OSError, ValueError, TypeError, KeyError) as error:
        record['error'] = f'{type(error).__name__}: {error}'
    results.append(record)
out.write_text(json.dumps(results, indent=2) + '\n')
