"""Reduce published scPerturb data and Cuomo training populations to portable arrays."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
ROUND4 = PROJECT / 'research/v4/r3_deep/round4'
DEFAULT = PROJECT / 'datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def aggregate_wells(path, genes, round4):
    with h5py.File(path) as handle:
        columns = ('cell_line', 'replicate', 'plate', 'well', 'perturbation')
        wells = pd.DataFrame({key: round4.category(handle, 'obs/'+key) for key in columns})
        wells['dose'] = handle['obs/dose_value'][:]
        wells['drug'] = wells['perturbation'].astype(str).str.lower().str.split(' (', regex=False).str[0].str.strip()
        selected = (handle['obs/time'][:] == 24) & wells['drug'].isin(round4.THERAPIES | {'control'})
        cells = np.flatnonzero(selected)
        fields = ['cell_line', 'replicate', 'plate', 'well', 'drug', 'dose']
        labels, groups = np.unique(wells.loc[selected, fields].to_numpy(dtype=str), axis=0, return_inverse=True)
        axis = np.asarray(round4.category(handle, 'var/ensembl_id')).astype(str)
        mapping = np.full(len(axis), -1, dtype=np.int16)
        for index, gene in enumerate(genes):
            column = np.flatnonzero(axis == gene)
            if len(column) != 1:
                raise ValueError(f'Nonunique Ensembl identity {gene}')
            mapping[column[0]] = index
        pointer = handle['X/indptr'][:]
        counts, indices = handle['X/data'], handle['X/indices']
        totals = np.zeros((len(labels), len(genes)), dtype=np.float64)
        for chunk in range(0, len(pointer)-1, 4096):
            stop = min(chunk+4096, len(pointer)-1)
            left, right = cells.searchsorted([chunk, stop])
            if left == right:
                continue
            offset = pointer[chunk]
            values = counts[offset:pointer[stop]]
            features = mapping[indices[offset:pointer[stop]]]
            for row in range(left, right):
                cell = cells[row]
                start, end = pointer[cell:cell+2]-offset
                present = features[start:end]
                observed = values[start:end]
                depth = observed.sum(dtype=np.int64)
                if depth <= 0 or np.any(observed < 0):
                    raise ValueError('Invalid raw library')
                panel = np.bincount(present[present >= 0], weights=observed[present >= 0], minlength=len(genes))
                totals[groups[row]] += np.log1p(panel*(10_000/depth)).astype(np.float32)
    sizes = np.bincount(groups)
    means = totals/sizes[:, None]
    control = labels[:, 4] == 'control'
    reference = {}
    for key in sorted(set(map(tuple, labels[control, :3]))):
        rows = np.flatnonzero(control & np.all(labels[:, :3] == key, axis=1))
        reference[key] = np.average(means[rows], axis=0, weights=sizes[rows])
    assert len(reference) == 48
    return labels[~control], means[~control], np.stack([reference[tuple(key)] for key in labels[~control, :3]]), sizes[~control]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--raw', type=Path, default=DEFAULT)
    args = cli.parse_args()
    panel = HERE.parent / 'panel.json'
    cuomo_archive = HERE.parent / 'panel.npz'
    genes = [feature.split('_', 1)[0] for feature in json.loads(panel.read_text(encoding='utf-8'))['features']]
    assert len(genes) == len(set(genes)) == 16
    with np.load(cuomo_archive, allow_pickle=False) as local:
        included = local['labels'] == 'train'
        cuomo = local['means'][included]
    assert cuomo.shape == (59, 3, 16)

    spec = importlib.util.spec_from_file_location('round4', ROUND4 / 'prepare.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    labels, target, source, counts = aggregate_wells(args.raw, genes, old)
    raw_sha256 = digest(args.raw)
    with np.load(ROUND4/'wells.npz', allow_pickle=False) as original:
        np.testing.assert_array_equal(labels, original['well_labels'])
        np.testing.assert_array_equal(counts, original['cell_counts'])
        np.testing.assert_array_equal(raw_sha256, original['archive_sha256'])
    _, line = np.unique(labels[:, 0], return_inverse=True)
    _, repeat = np.unique(labels[:, 1], return_inverse=True)
    _, plate = np.unique(labels[:, :3], axis=0, return_inverse=True)
    drug_names, drug = np.unique(labels[:, 4], return_inverse=True)
    assert len(drug_names) == 11
    dose = labels[:, 5].astype(float)
    for plate_id in np.unique(plate):
        rows = source[plate == plate_id]
        np.testing.assert_array_equal(rows, np.broadcast_to(rows[0], rows.shape))
    np.savez_compressed(HERE/'aggregate.npz', genes=genes, cuomo=cuomo, source=source, target=target,
                        line=line, repeat=repeat, plate=plate, drug=drug, dose=dose, cells=counts)
    result = {'raw_sciplex_sha256': raw_sha256, 'panel_sha256': digest(panel),
              'cuomo_panel_sha256': digest(cuomo_archive), 'original_wells_sha256': digest(ROUND4/'wells.npz'),
              'original_preparation_sha256': digest(ROUND4/'prepare.py'),
              'aggregate_sha256': digest(HERE/'aggregate.npz'),
              'cuomo_population_sequences': len(cuomo), 'treated_wells': len(source),
              'reference_groups': len(np.unique(plate)), 'well_alignment_and_reference_checks': 'passed'}
    (HERE/'aggregate-receipt.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
