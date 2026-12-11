"""Rebuild the Jerber study's untreated population means on the Cuomo panel."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform

import h5py
import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
R5_PANEL = HERE.parents[1] / 'causal_queries/cuomo_means.npz'
PROJECT = HERE.parents[3]
DATA = PROJECT / 'datatset'
JERBER = DATA / 'Jerber 2021/all_timepoints_subsampled.h5'
TABULA = DATA / 'CELLxGENE Census/Tabula_Sapiens 2.0 _All Cells.h5ad'
AUDIT = PROJECT / 'research/phase4_r2/manifests/data_audit.json'


def text_column(field):
    if isinstance(field, h5py.Dataset):
        return field.asstr()[:]
    categories = field['categories'].asstr()[:]
    codes = field['codes'][:]
    values = np.full(len(codes), '', dtype=object)
    values[codes >= 0] = categories[codes[codes >= 0]]
    return values


def component_ids(links):
    membership = {}
    for first in sorted(links):
        if first in membership:
            continue
        found, stack = set(), [first]
        while stack:
            node = stack.pop()
            if node not in found:
                found.add(node)
                stack.extend(links[node] - found)
        label = min(pool for kind, pool in found if kind == 'pool')
        membership.update(dict.fromkeys(found, label))
    return membership


def main():
    with np.load(R5_PANEL, allow_pickle=False) as stored:
        candidate_genes = stored['gene'].tolist()
    with h5py.File(TABULA) as file:
        genes = text_column(file['raw/var/_index'])
        symbols = text_column(file['raw/var/feature_name'])
    mapping, frequency = dict(zip(genes, symbols)), Counter(symbols)
    expected = json.loads(AUDIT.read_text(encoding='utf-8'))['jerber']
    with h5py.File(JERBER) as file:
        symbols = file['var'][:]['index'].astype(str)
        lookup = {symbol: i for i, symbol in enumerate(symbols)}
        assert len(lookup) == len(symbols)
        genes = [gene for gene in candidate_genes if gene in mapping
                 and frequency[mapping[gene]] == 1 and mapping[gene] in lookup]
        columns = np.array([lookup[mapping[gene]] for gene in genes])
        meta = file['obs'][:]
        decoded = {}
        for key in ('donor_id', 'pool_id', 'sample_id', 'time_point', 'treatment'):
            labels = file[f'uns/{key}_categories'].asstr()[:]
            assert (meta[key] >= 0).all() and (meta[key] < len(labels)).all()
            decoded[key] = labels[meta[key]]
        donor, pool, sample, time, treatment = decoded.values()
        assert metadata_shape(file) == (len(meta), len(symbols))
        assert set(np.unique(time)) == {'D11', 'D30', 'D52'}
        links = defaultdict(set)
        for a, b, c in set(zip(donor, pool, sample)):
            node = ('donor', a)
            for other in (('pool', b), ('sample', c)):
                links[node].add(other)
                links[other].add(node)
        membership = component_ids(links)
        groups = sorted(set(zip(donor, pool)))
        population = {key: i for i, key in enumerate(groups)}
        stages = {'D11': 0, 'D30': 1, 'D52': 2}
        chosen_population = np.array([population[a, b] for a, b in zip(donor, pool)])
        chosen_time = np.array([stages[key] for key in time])
        selected = treatment == 'NONE'
        sums = np.zeros((len(groups), 3, len(genes)))
        counts = np.zeros((len(groups), 3), dtype=np.int64)
        pointers = file['X/indptr'][:]
        for start in range(0, len(meta), 2048):
            stop = min(start + 2048, len(meta))
            use = selected[start:stop]
            if use.any():
                left, right = pointers[[start, stop]]
                values = file['X/data'][left:right]
                assert np.isfinite(values).all() and (values >= 0).all()
                block = csr_matrix((values, file['X/indices'][left:right], pointers[start:stop+1]-left),
                                   shape=(stop-start, len(symbols)))[use]
                totals = np.asarray(block.sum(1), dtype=float).ravel()
                assert (totals > 0).all()
                normalized = np.log1p(block[:, columns].toarray() * (1e4/totals)[:, None])
                index = (chosen_population[start:stop][use], chosen_time[start:stop][use])
                np.add.at(sums, index, normalized)
                np.add.at(counts, index, 1)
    assert counts.sum() == int(selected.sum()) == 161584
    unit = np.array([membership['donor', a] for a, _ in groups], dtype=str)
    assert len(np.unique(unit)) == len(expected['components']) == 3
    means = np.divide(sums, counts[..., None], out=np.full_like(sums, np.nan), where=counts[..., None] > 0)
    out = HERE / 'jerber_means.npz'
    np.savez_compressed(out, mean=means, counts=counts, unit=unit, gene=genes,
                        donor=np.asarray([a for a, _ in groups], dtype=str),
                        pool=np.asarray([b for _, b in groups], dtype=str), days=[11, 30, 52])
    with JERBER.open('rb') as stream:
        hash_value = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b''):
            hash_value.update(block)
    receipt = {'expression_source': JERBER.name, 'source_bytes': JERBER.stat().st_size,
               'source_sha256': hash_value.hexdigest(), 'atlas_use': 'raw/var feature identifiers only',
               'python': platform.python_version(), 'numpy': np.__version__, 'h5py': h5py.__version__,
               'panel_sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
               'genes': len(genes), 'untreated_cells': int(counts.sum()),
               'components': {str(u): int(((unit == u) & (counts >= 10).all(1)).sum()) for u in np.unique(unit)}}
    print(json.dumps(receipt, indent=2), flush=True)
    (HERE/'jerber_preparation.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')


def metadata_shape(file):
    return tuple(file['X'].attrs['h5sparse_shape'])


if __name__ == '__main__':
    main()
