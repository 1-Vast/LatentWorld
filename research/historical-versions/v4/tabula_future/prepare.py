import argparse
from pathlib import Path
import json
import h5py
import numpy as np
from scipy.sparse import csr_matrix


def extract(source, panel_file, out):
    panel = json.loads(panel_file.read_text(encoding='utf-8-sig'))['expression_genes']
    with h5py.File(source) as atlas:
        raw = atlas['raw/X']
        var = atlas['raw/var']
        names = {name: index for index, name in enumerate(var[var.attrs['_index']].asstr()[:])}
        cols = [names[name] for name in panel]
        donors = atlas['obs/donor_id/codes'][:]
        sample = atlas['obs/sample_id/codes'][:]
        valid = atlas['obs/is_primary_data'][:].astype(bool) & (donors >= 0) & (sample >= 0)
        roles = np.full(len(donors), -1, dtype=np.int8)
        # Omit ambiguous samples rather than leak physical source across donor partitions.
        pairs = np.unique(np.column_stack((sample[valid], donors[valid])), axis=0)
        samples, counts = np.unique(pairs[:, 0], return_counts=True)
        valid &= ~np.isin(sample, samples[counts > 1])
        unique = np.unique(donors[valid])
        order = np.random.default_rng(71).permutation(unique)
        held = max(1, len(order) // 6)
        roles[valid] = np.where(np.isin(donors[valid], order[:held]), 2,
                                np.where(np.isin(donors[valid], order[held:2*held]), 1, 0))
        pointers = raw['indptr'][:]
        out.mkdir(parents=True, exist_ok=False)
        x = np.lib.format.open_memmap(out/'expression.npy', mode='w+', dtype=np.float32,
                                    shape=(len(pointers)-1, len(cols)))
        for start in range(0, len(x), 8192):
            stop = min(start+8192, len(x))
            left, right = pointers[start], pointers[stop]
            values = raw['data'][left:right]
            if not np.isfinite(values).all() or (values < 0).any() or not np.all(values == values.round()):
                raise ValueError(f'Invalid raw counts in rows {start}:{stop}')
            sparse = csr_matrix((values, raw['indices'][left:right], pointers[start:stop+1]-left),
                                shape=(stop-start, len(names)))
            denominator = np.asarray(sparse.sum(1)).ravel()
            roles[start:stop][denominator <= 0] = -1
            x[start:stop] = np.log1p(sparse[:, cols].toarray() * (10000 / np.maximum(denominator, 1))[:, None])
            if start % 131072 == 0:
                print('atlas rows', stop, '/', len(x), flush=True)
        x.flush()
    np.savez(out/'groups.npz', donor=donors, split=roles)
    data = {'source_bytes': source.stat().st_size, 'assembly': 'raw/X', 'cells': len(x),
            'eligible': int((roles>=0).sum()), 'features': panel,
            'cells_by_split': [int((roles==n).sum()) for n in range(3)],
            'donors_by_split': [int(len(np.unique(donors[roles==n]))) for n in range(3)]}
    print(data['cells_by_split'],data['donors_by_split'],flush=True)
    (out/'atlas.json').write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract fixed-panel expression from the full atlas CSR')
    for parameter in ('source','panel','out'):
        parser.add_argument('--'+parameter,type=Path,required=True)
    args = parser.parse_args()
    extract(args.source, args.panel, args.out)
