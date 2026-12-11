"""Inspect the published Seurat sample metadata without evaluating R code."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import warnings

import pandas as pd
import rdata


def inspect(source):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Missing constructor for R class')
        objects = rdata.conversion.convert(rdata.parser.parse_file(source))
    reports = {}
    for name, obj in objects.items():
        slots = vars(obj) if hasattr(obj, '__dict__') else {}
        meta = slots.get('meta.data')
        record = {'slots': sorted(slots), 'metadata_fields': [], 'categories': {}}
        if isinstance(meta, pd.DataFrame):
            assert meta.index.is_unique
            record['cells'] = len(meta)
            record['metadata_fields'] = list(map(str, meta.columns))
            grouping = []
            for field in meta:
                values = meta[field].astype('string').fillna('<missing>')
                if not 1 < values.nunique() <= 40:
                    continue
                record['categories'][str(field)] = {str(k): int(v) for k, v in values.value_counts().items()}
                if any(word in str(field).lower() for word in ('stage', 'day', 'cellline', 'donor', 'sample', 'orig.ident', 'batch', 'time', 'group')):
                    grouping.append(field)
            if grouping:
                grouped = meta[grouping].astype('string').fillna('<missing>').value_counts()
                if len(grouped) <= 500:
                    record['sample_groups'] = [dict(values=list(keys), cells=int(count)) for keys, count in grouped.items()]
        reports[str(name)] = record
    assert any(r['metadata_fields'] for r in reports.values()), 'No Seurat cell metadata located'
    return reports


if __name__ == '__main__':
    source, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(inspect(source), indent=2) + '\n')
