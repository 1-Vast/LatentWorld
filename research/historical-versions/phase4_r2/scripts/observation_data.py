import argparse
import csv
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from audit_data import column, decode


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else stream_sha(stream)


def stream_sha(stream):
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 22), b''):
        value.update(block)
    return value.hexdigest()


def cuomo(root, genes):
    meta = root / 'cell_metadata_cols.tsv'
    expression = root / 'log_normalised_counts.csv.zip'
    with meta.open(newline='', encoding='utf-8') as stream:
        reader = csv.reader(stream, delimiter='\t')
        header = next(reader)
        positions = [1 + header.index(field) for field in ('donor', 'experiment', 'day', 'cell_name')]
        records = list(reader)
    axis = [row[0] for row in records]
    donor, group, stage, ids = np.array([[row[i] for i in positions] for row in records]).T
    if axis != ids.tolist() or len(set(axis)) != len(axis):
        raise ValueError('Cuomo metadata identity mismatch')
    lookup = {gene: i for i, gene in enumerate(genes)}
    x = np.zeros((len(ids), len(genes)), dtype=np.float32)
    observed = np.zeros(len(genes), dtype=bool)
    seen = set()
    with ZipFile(expression) as archive, archive.open(archive.namelist()[0]) as raw:
        for line_number, line in enumerate(io.TextIOWrapper(raw, encoding='utf-8'), start=1):
            if line_number == 1:
                if next(csv.reader([line]))[1:] != axis:
                    raise ValueError('Cuomo matrix axis mismatch')
                continue
            label, values = line.split(',', 1)
            gene = label.strip('"').split('_', 1)[0]
            if gene in seen:
                raise ValueError(f'Duplicate Cuomo ID: {gene}')
            seen.add(gene)
            if gene in lookup:
                index = lookup[gene]
                array = np.fromstring(values, dtype=np.float32, sep=',')
                if len(array) != len(ids) or not np.isfinite(array).all():
                    raise ValueError(f'Incomplete Cuomo row: {gene}')
                x[:, index] = array
                observed[index] = True
    return x, observed, donor, group, stage, [meta, expression], len(seen)


def jerber(path, tabula, genes):
    with h5py.File(tabula) as atlas:
        identity = column(atlas['raw/var/_index'])
        symbols = column(atlas['raw/var/feature_name'])
    gene_to_symbol = dict(zip(identity, symbols))
    counts = Counter(symbols)
    with h5py.File(path) as source:
        names = decode(source['var'][:]['index'])
        columns = {name: i for i, name in enumerate(names)}
        if len(columns) != len(names):
            raise ValueError('Duplicate Jerber gene symbols')
        eligible = [(i, columns[gene_to_symbol[gene]]) for i, gene in enumerate(genes)
                    if counts[gene_to_symbol[gene]] == 1 and gene_to_symbol[gene] in columns]
        targets, selected = np.asarray(eligible).T
        meta = source['obs'][:]
        fields = []
        for field in ('donor_id', 'pool_id', 'time_point', 'treatment'):
            names_for_field = decode(source[f'uns/{field}_categories'][:])
            fields.append(np.array([names_for_field[i] if i >= 0 else '<missing>' for i in meta[field]]))
        donor, group, stage, treatment = fields
        matrix = source['X']
        pointers = matrix['indptr'][:]
        untreated = treatment == 'NONE'
        output_index = np.cumsum(untreated) - 1
        x = np.zeros((untreated.sum(), len(genes)), dtype=np.float32)
        for start in range(0, len(meta), 2048):
            end = min(start + 2048, len(meta))
            keep = untreated[start:end]
            if keep.any():
                offset, stop = pointers[[start, end]]
                batch = csr_matrix((matrix['data'][offset:stop], matrix['indices'][offset:stop],
                                    pointers[start:end+1]-offset), shape=(end-start,len(names)))
                batch = batch[keep]
                totals = np.asarray(batch.sum(axis=1)).ravel()
                if np.any(totals <= 0):
                    raise ValueError('Empty Jerber expression row')
                selected_values = batch[:, selected].toarray()
                x[np.ix_(output_index[start:end][keep], targets)] = np.log1p(1e4 * selected_values / totals[:, None])
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite Jerber expression')
    observed = np.isin(np.arange(len(genes)), targets)
    return x, observed, donor[untreated], group[untreated], stage[untreated], [path], len(names)


def main():
    parser = argparse.ArgumentParser(description='Read fixed observational expression panels')
    for arg in ('root', 'tabula', 'static', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--study', choices=('cuomo', 'jerber'), required=True)
    args = parser.parse_args()
    with np.load(args.static, allow_pickle=False) as bundle:
        genes = bundle['genes'].astype(str)
    if args.study == 'cuomo':
        values = cuomo(args.root / 'Cuomo 2020', genes)
    else:
        values = jerber(args.root / 'Jerber 2021/all_timepoints_subsampled.h5', args.tabula, genes)
    x, observed, donor, group, stage, paths, features = values
    if not observed.any() or any('<missing>' in field for field in (donor, group, stage)):
        raise ValueError('Missing group identity or no measured feature coverage')
    args.out.mkdir(parents=True, exist_ok=False)
    for key, value in dict(x=x, observed=observed, donor=donor, group=group, stage=stage, genes=genes).items():
        np.save(args.out / f'{key}.npy', value, allow_pickle=False)
    receipt = {'study':args.study,'input_sha256':{str(path):digest(path) for path in paths},
               'panel_source_sha256':digest(args.static), 'feature_rows':features,
               'cells':len(x),'measured_genes':genes[observed].tolist(), 'missing_genes':genes[~observed].tolist()}
    if args.study == 'jerber':
        receipt['symbol_map_source'] = str(args.tabula)
        receipt['symbol_map_source_sha256'] = digest(args.tabula)
    (args.out / 'data_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()

