"""Benchmark frozen SE-600M on the already sampled Parse reference cells."""
import argparse
import json
from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from audit_data import column
from observation_data import digest
from observation_probe import predict


def run(args):
    with np.load(args.clouds, allow_pickle=False) as data:
        observed = data['observed']
        cells = data['x'][:, :, observed]
        genes = data['genes'][observed]
        donors = data['donors'].tolist()
        rows = data['rows'][::2].reshape(-1).astype(str)
    n_donors, n_cells = len(donors), cells.shape[1]
    if len(rows) != n_donors * n_cells or len(set(rows)) != len(rows):
        raise ValueError('Unexpected source row identifiers')
    source = cells[::2]
    if args.tabula:
        with h5py.File(args.tabula, 'r') as atlas:
            names = dict(zip(column(atlas['raw/var/_index']), column(atlas['raw/var/feature_name'])))
        features = pd.DataFrame({'gene_name': [names[gene] for gene in genes]}, index=genes)
        if not features['gene_name'].is_unique:
            raise ValueError('Ambiguous symbols on the measured panel')
        anndata.AnnData(csr_matrix(source.reshape(-1, len(genes))),
                        obs=pd.DataFrame(index=rows), var=features).write_h5ad(args.out)
        return

    audit = json.loads(args.audit.read_text(encoding='utf-8-sig'))
    embedding = anndata.read_h5ad(args.embedding, backed='r')
    try:
        if embedding.obs_names.tolist() != rows.tolist():
            raise ValueError('Sampled reference rows and embedding order differ')
        vectors = np.asarray(embedding.obsm['X_emb'])
    finally:
        embedding.file.close()
    if vectors.shape != (len(rows), 2058) or not np.isfinite(vectors).all():
        raise ValueError('Unexpected SE-600M embedding')
    vectors = vectors[:, :2048].reshape(n_donors, n_cells, 2048).mean(1, dtype=np.float64)
    reference = source.mean(1, dtype=np.float64)
    target = cells[1::2].mean(1, dtype=np.float64)
    panel = {'RNA': reference, 'SE600M': vectors}
    records, selections = [], []
    for fold, split in enumerate(audit['folds']):
        train, test = (np.array([donors.index(donor) for donor in split[f'{role}_donors']])
                       for role in ('train', 'test'))
        if set(train) & set(test) or len(train) + len(test) != n_donors:
            raise ValueError('Invalid donor fold')
        predictions = {'mean_shift': reference[test] + (target[train] - reference[train]).mean(0)}
        for representation, values in panel.items():
            for method in ('ridge', 'krr'):
                grid = [(alpha, factor) for alpha in (0.01, 0.1, 1, 10)
                        for factor in ((1,) if method == 'ridge' else (0.5, 2))]
                best = min(grid, key=lambda setting: np.mean([
                    np.square(predict(values, target, train[train != i], np.array([i]), method, setting)
                              - target[i]).mean()
                    for i in train
                ]))
                arm = f'{representation}_{method}'
                selections.append(dict(fold=fold, arm=arm, alpha=best[0], bandwidth_factor=best[1]))
                predictions[arm] = predict(values, target, train, test, method, best)
        for arm, predicted in predictions.items():
            records.extend(dict(fold=fold, donor=donors[i], arm=arm,
                                rmse=float(np.square(row - target[i]).mean() ** 0.5))
                           for i, row in zip(test, predicted))
    if len({(r['donor'], r['arm']) for r in records}) != len(records) or len(records) != 5 * n_donors:
        raise ValueError('Unexpected scored donor coverage')
    receipt = dict(study='Parse 100K', source='same-endpoint PBS reference',
                   cells_per_population=n_cells, measured_genes=len(genes), embedding_dimensions=2048,
                   clouds_sha256=digest(args.clouds), split_manifest_sha256=digest(args.audit),
                   embedding_sha256=digest(args.embedding), script_sha256=digest(Path(__file__)),
                   rows=records, selections=selections)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clouds', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--tabula', type=Path, help='Prepare the source-only SE-600M input')
    mode.add_argument('--embedding', type=Path, help='Score the encoded source cells')
    parser.add_argument('--audit', type=Path)
    args = parser.parse_args()
    if args.embedding and not args.audit:
        parser.error('--embedding requires --audit')
    run(args)
