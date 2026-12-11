"""Reduce the fixed public sci-Plex archival slice to plate-matched well means."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


THERAPIES = {'baricitinib', 'bosutinib', 'dasatinib', 'fedratinib', 'fulvestrant',
             'lapatinib', 'nilotinib', 'nintedanib', 'regorafenib', 'trametinib',
             'triamcinolone acetonide'}


def category(handle, name):
    group = handle[name]
    return pd.Categorical.from_codes(group['codes'][:], group['categories'].asstr()[:])


def prepare(archive, manifest, output):
    genes = json.loads(manifest.read_text(encoding='utf-8-sig'))['expression_genes']
    digest = hashlib.sha256()
    with archive.open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            digest.update(block)
    with h5py.File(archive) as handle:
        wells = pd.DataFrame({key: category(handle, 'obs/' + key) for key in
                              ('cell_line', 'replicate', 'plate', 'well', 'perturbation')})
        wells['dose'] = handle['obs/dose_value'][:]
        names = wells['perturbation'].astype(str).str.lower().str.split(' (', regex=False).str[0].str.strip()
        chosen = (handle['obs/time'][:] == 24) & names.isin(THERAPIES | {'control'})
        wells = wells.loc[chosen].copy()
        wells['drug'] = names.loc[chosen]
        keys = ['cell_line', 'replicate', 'plate', 'well', 'drug', 'dose']
        selected_rows = wells.index.to_numpy()
        identities = list(wells[keys].itertuples(index=False, name=None))
        labels, group_index = np.unique(np.asarray(identities, dtype=str), axis=0, return_inverse=True)
        ensembl = np.asarray(category(handle, 'var/ensembl_id')).astype(str)
        feature_map = np.full(len(ensembl), -1, dtype=np.int16)
        for number, gene in enumerate(genes):
            locations = np.flatnonzero(ensembl == gene)
            if len(locations) != 1:
                raise ValueError(f'Ambiguous panel gene {gene}')
            feature_map[locations[0]] = number
        pointers = handle['X/indptr'][:]
        count = handle['X/data']
        column = handle['X/indices']
        density = np.empty((len(wells), len(genes)), dtype=np.float32)
        # HDF5 compressed chunks are read sequentially within each bounded span.
        for start in range(0, len(pointers) - 1, 4096):
            stop = min(start + 4096, len(pointers) - 1)
            left, right = selected_rows.searchsorted([start, stop])
            if left == right:
                continue
            base = pointers[start]
            end = pointers[stop]
            counts = count[base:end]
            indices = column[base:end]
            for pos in range(left, right):
                row = selected_rows[pos]
                a, b = pointers[row:row + 2] - base
                observed = counts[a:b]
                total = observed.sum(dtype=np.int64)
                if total <= 0 or np.any(observed < 0):
                    raise ValueError(f'Invalid library counts at row {row}')
                mapped = feature_map[indices[a:b]]
                in_panel = mapped >= 0
                normalized = np.bincount(mapped[in_panel], weights=observed[in_panel], minlength=len(genes))
                density[pos] = np.log1p(normalized * (10_000 / total))
    sums = np.zeros((len(labels), len(genes)), dtype=np.float64)
    np.add.at(sums, group_index, density)
    sizes = np.bincount(group_index)
    means = sums / sizes[:, None]
    control = labels[:, 4] == 'control'
    refs = {}
    for key in sorted(set(map(tuple, labels[control, :3]))):
        rows = np.flatnonzero(control & np.all(labels[:, :3] == key, axis=1))
        refs[key] = np.average(means[rows], weights=sizes[rows], axis=0)
    treated = ~control
    base = np.stack([refs[tuple(key)] for key in labels[treated, :3]])
    out = dict(genes=genes, observed=means[treated], reference=base, well_labels=labels[treated],
               control_labels=labels[control], control_cells=density[control[group_index]],
               control_cell_groups=labels[group_index[control[group_index]], :3],
               cell_counts=sizes[treated], archive_sha256=digest.hexdigest())
    expected = (264, 256)
    if out['observed'].shape != expected or len(refs) != 48:
        raise ValueError(f'Well support changed: {out["observed"].shape}, {len(refs)} controls')
    np.savez_compressed(output, **out)
    print(json.dumps({'archive_sha256': digest.hexdigest(), 'cells': len(wells),
                      'control_cells': len(out['control_cells']), 'treated_wells': expected[0],
                      'control_plate_groups': len(refs), 'panel': len(genes)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('archive', 'manifest', 'out'):
        parser.add_argument('--' + option, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.manifest, args.out)

