"""Audit the paired RNA and ADT axes of the released BMMC matrix."""
import argparse
from collections import Counter
import json
from pathlib import Path

import h5py
import numpy as np

from audit_data import column, decode
from observation_data import digest


def labels(group, key):
    table = group.get('__categories')
    if table is None or key not in table:
        return column(group[key])
    names = decode(table[key][:])
    codes = group[key][:]
    if np.any(codes < 0) or np.any(codes >= len(names)):
        raise ValueError(f'Missing or invalid {key} labels')
    return names[codes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with h5py.File(args.data, 'r') as handle:
        obs, var = handle['obs'], handle['var']
        cell_ids, features = column(obs['_index']), column(var['_index'])
        modality = labels(var, 'feature_types')
        if len(set(cell_ids)) != len(cell_ids) or len(set(zip(modality, features))) != len(features):
            raise ValueError('Nonunique cell IDs or modality-qualified feature names')
        site, donor = labels(obs, 'Site'), labels(obs, 'DonorID')
        if set(modality) != {'ADT', 'GEX'}:
            raise ValueError('Unexpected modalities')
        counts = handle['layers/counts']
        if tuple(counts.attrs['shape']) != (len(cell_ids), len(features)) or not np.array_equal(counts.attrs['shape'], handle['X'].attrs['shape']):
            raise ValueError('Count and expression axes disagree')
        pointers = counts['indptr'][:]
        if len(pointers) != len(cell_ids) + 1 or pointers[0] != 0 or pointers[-1] != len(counts['data']) or np.any(np.diff(pointers) < 0):
            raise ValueError('Invalid CSR pointers')
        gex = np.zeros(len(cell_ids), dtype=bool)
        adt = np.zeros(len(cell_ids), dtype=bool)
        for start in range(0, len(cell_ids), 1024):
            end = min(start + 1024, len(cell_ids))
            lo, hi = pointers[[start, end]]
            indexes = counts['indices'][lo:hi]
            values = counts['data'][lo:hi]
            if np.any(indexes < 0) or np.any(indexes >= len(features)) or np.any(values < 0) or not np.isfinite(values).all():
                raise ValueError('Invalid count entry')
            local_rows = np.repeat(np.arange(start, end), np.diff(pointers[start:end + 1]))
            positive = values > 0
            gex[local_rows[positive & (modality[indexes] == 'GEX')]] = True
            adt[local_rows[positive & (modality[indexes] == 'ADT')]] = True
        units = Counter((str(s), str(d)) for s, d in zip(site[gex & adt], donor[gex & adt]))
        site_folds = []
        for heldout in sorted(set(site)):
            test_donors = {str(d) for s, d in units if s == heldout}
            train = {(s,d):n for (s,d),n in units.items() if s != heldout and d not in test_donors}
            site_folds.append({'site':str(heldout),'test_donors':sorted(test_donors),
                               'train_donors':sorted({d for _,d in train}), 'train_cells':sum(train.values()),
                               'test_cells':sum(n for (s,_),n in units.items() if s == heldout)})
        result = dict(dataset='GSE194122 BMMC', archive_sha256=digest(args.archive), h5ad_sha256=digest(args.data),
                      rows=len(cell_ids), bare_feature_duplicates=len(features)-len(set(features)), feature_counts=Counter(modality.tolist()), paired_nonzero=int((gex & adt).sum()),
                      gex_only_nonzero=int((gex & ~adt).sum()), adt_only_nonzero=int((adt & ~gex).sum()),
                      both_zero=int((~gex & ~adt).sum()), sites=site_folds,
                      site_donor_counts=[{'site':s,'donor':d,'cells':n} for (s,d),n in sorted(units.items())])
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

