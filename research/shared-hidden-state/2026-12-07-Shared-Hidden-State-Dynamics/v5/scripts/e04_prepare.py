"""Prepare frozen-axis log1p(CP10k) atlas views from a CSR H5AD raw counts layer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix


def values(node):
    if isinstance(node, h5py.Group):
        codes = node['codes'][:]
        categories = np.append(node['categories'].asstr()[:], '')
        return categories[codes]
    return node.asstr()[:]


def sha256(path):
    with open(path, 'rb') as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
        return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h5ad', type=Path, required=True)
    parser.add_argument('--axis', type=Path, required=True)
    parser.add_argument('--natural-axis', type=Path, help='NPZ containing frozen feature_names only used for matching')
    parser.add_argument('--reuse-extraction', action='store_true', help='Verify and hash a completed extraction after an interrupted manifest write')
    parser.add_argument('--sample-column', default='sample_id')
    parser.add_argument('--require-observation', action='append', default=[], metavar='COLUMN=VALUE')
    parser.add_argument('--training-only', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--validation-donors', nargs='+', default=['TSP4', 'TSP8', 'TSP25'])
    parser.add_argument('--test-donors', nargs='+', default=['TSP7', 'TSP12', 'TSP30'])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'manifest.json').exists():
        raise FileExistsError('Output already prepared')
    with args.axis.open(newline='', encoding='utf-8') as handle:
        axis = list(csv.DictReader(handle, delimiter='\t'))
    if args.natural_axis:
        symbols = {row['gene_id']: row['gene_symbol'] for row in axis}
        with np.load(args.natural_axis, allow_pickle=True) as natural:
            axis = [{'gene_id': str(gene), 'gene_symbol': symbols.get(str(gene), '')} for gene in natural['feature_names']]
    ids = [row['gene_id'] for row in axis]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate genes in frozen axis')
    with h5py.File(args.h5ad, 'r') as atlas:
        obs = atlas['obs']
        donor, sample, tissue, cell_type = [values(obs[key]) for key in ('donor_id', args.sample_column, 'tissue', 'cell_type')]
        primary = obs['is_primary_data'][:]
        healthy = values(obs['disease']) == 'normal'
        eligible = primary & healthy & (donor != '') & (sample != '')
        for requirement in args.require_observation:
            column, expected = requirement.split('=', 1)
            eligible &= values(obs[column]) == expected
        val_donors = set() if args.training_only else set(args.validation_donors)
        test_donors = set() if args.training_only else set(args.test_donors)
        if val_donors & test_donors or not (val_donors | test_donors) <= set(donor[eligible]):
            raise ValueError('Invalid donor partition')
        split = np.full(len(donor), -1, dtype=np.int8)
        split[eligible] = 0
        split[eligible & np.isin(donor, list(val_donors))] = 1
        split[eligible & np.isin(donor, list(test_donors))] = 2
        if sum(len(set(sample[split == part])) for part in range(3)) != len(set(sample[eligible])):
            raise ValueError('A sample crosses donor partitions')
        metadata = {'split': split}
        for key, label in [('donor', donor), ('sample', sample), ('tissue', tissue), ('cell_type', cell_type)]:
            categories, codes = np.unique(label, return_inverse=True)
            metadata[key] = codes.astype(np.int32)
            metadata[key + '_names'] = categories.astype(str)
        raw = atlas['raw']['X']
        available = values(atlas['raw']['var']['_index'])
        columns = {gene: idx for idx, gene in enumerate(available)}
        missing = [gene for gene in ids if gene not in columns]
        measured = np.array([gene in columns for gene in ids])
        selection = [columns[gene] for gene in ids if gene in columns]
        raw_var = atlas['raw']['var']
        ercc = raw_var['ercc'][:] if 'ercc' in raw_var else np.char.startswith(available.astype(str), 'ERCC-')
        if args.training_only:
            metadata['measured'] = measured[None, :]
        if args.reuse_extraction:
            recorded = dict(np.load(args.out / 'metadata.npz'))
            matrix = np.load(args.out / 'expression.npy', mmap_mode='r')
            if matrix.shape != (len(donor), len(ids)) or any(not np.array_equal(recorded[k], v) for k, v in metadata.items() if k != 'split'):
                raise ValueError('Prior extraction does not match source metadata or expected shape')
            with (args.out / 'axis.tsv').open(encoding='utf-8') as handle:
                if [row['ensembl'] for row in csv.DictReader(handle, delimiter='\t')] != ids:
                    raise ValueError('Prior extraction has a different feature axis')
            if np.any((recorded['split'] >= 0) & (recorded['split'] != split)):
                raise ValueError('Prior extraction has a different donor split')
            no_library = int(np.sum((split >= 0) & (recorded['split'] < 0)))
            split = recorded['split']
        else:
            matrix = np.lib.format.open_memmap(args.out / 'expression.npy', mode='w+', dtype=np.float16, shape=(len(donor), len(ids)))
            row_ptr = raw['indptr'][:]
            no_library = 0
            for start in range(0, len(donor), 4096):
                stop = min(start + 4096, len(donor))
                start_nnz, stop_nnz = row_ptr[start], row_ptr[stop]
                indices = raw['indices'][start_nnz:stop_nnz]
                counts = raw['data'][start_nnz:stop_nnz]
                if not np.isfinite(counts).all() or (counts < 0).any():
                    raise ValueError(f'Invalid raw counts in rows {start}:{stop}')
                rows = np.repeat(np.arange(stop-start), np.diff(row_ptr[start:stop + 1]))
                library = np.bincount(rows, weights=np.where(ercc[indices], 0, counts), minlength=stop-start)
                bad_library = library <= 0
                no_library += int(bad_library.sum())
                split[start:stop][bad_library] = -1
                sparse = csr_matrix((counts, indices, row_ptr[start:stop + 1] - start_nnz), shape=(stop-start, len(available)))
                dense = sparse[:, selection].toarray()
                dense *= (1e4 / np.maximum(library, 1)).astype(np.float32)[:, None]
                np.log1p(dense, out=dense)
                if measured.all():
                    matrix[start:stop] = dense
                else:
                    full = np.zeros((stop - start, len(ids)), dtype=np.float16)
                    full[:, measured] = dense
                    matrix[start:stop] = full
                if start % (4096 * 32) == 0:
                    print(f'Prepared {stop:,} cells', flush=True)
            matrix.flush()
            np.savez_compressed(args.out / 'metadata.npz', **metadata)
            with (args.out / 'axis.tsv').open('w', encoding='utf-8', newline='') as handle:
                writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
                writer.writerow(['index', 'ensembl', 'symbol'])
                writer.writerows((index, row['gene_id'], row['gene_symbol']) for index, row in enumerate(axis))
        groups = {}
        for index, name in enumerate(['train', 'validation', 'test']):
            subset = split == index
            groups[name] = {'cells': int(subset.sum()), 'donors': sorted(set(donor[subset])),
                            'samples': len(set(sample[subset])), 'tissues': len(set(tissue[subset]))}
        summary = {'source': str(args.h5ad), 'source_bytes': args.h5ad.stat().st_size,
                   'source_title': atlas['uns']['title'].asstr()[()],
                   'citation': atlas['uns']['citation'].asstr()[()], 'source_shape': list(map(int, raw.attrs['shape'])),
                   'genes': len(ids), 'missing_from_atlas': missing, 'frozen_axis_source': str(args.natural_axis or args.axis), 'axis_sha256': sha256(args.out / 'axis.tsv'),
                   'metadata_sha256': sha256(args.out / 'metadata.npz'), 'expression_sha256': sha256(args.out / 'expression.npy'),
                   'excluded_no_library': no_library, 'groups': groups, 'sample_column': args.sample_column,
                   'observation_filters': args.require_observation,
                   'normalization': 'log1p(raw count * 10000 / sum of all non-ERCC raw counts per cell)'}
        (args.out / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
