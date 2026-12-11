"""Prepare the existing frozen study panel for State embedding inference."""
import argparse
from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from audit_data import column


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('study', 'tabula', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--log2-input', action='store_true')
    args = parser.parse_args()
    with h5py.File(args.tabula, 'r') as atlas:
        symbols = dict(zip(column(atlas['raw/var/_index']), column(atlas['raw/var/feature_name'])))
    measured = np.load(args.study / 'observed.npy', allow_pickle=False)
    genes = np.load(args.study / 'genes.npy', allow_pickle=False)[measured]
    features = pd.DataFrame({'gene_name': [symbols[gene] for gene in genes]}, index=genes)
    if not features['gene_name'].is_unique:
        raise ValueError('Ambiguous symbols on frozen panel')
    matrix = np.load(args.study / 'x.npy', mmap_mode='r', allow_pickle=False)
    blocks = []
    for start in range(0, len(matrix), 2048):
        values = matrix[start:start + 2048, measured]
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('Expected finite nonnegative log-expression')
        if args.log2_input:
            values *= np.log(2)
        blocks.append(csr_matrix(values))
    from scipy.sparse import vstack
    anndata.AnnData(vstack(blocks, format='csr'), var=features).write_h5ad(args.out)


if __name__ == '__main__':
    main()
