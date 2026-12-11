"""Join study-specific prepared atlas views while retaining measurement and source IDs."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from e04_prepare import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', nargs='+', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'manifest.json').exists():
        raise FileExistsError('Joined corpus already exists')
    manifests, matrices, metadata = [], [], []
    for source in args.data:
        manifests.append(json.loads((source / 'manifest.json').read_text(encoding='utf-8')))
        matrices.append(np.load(source / 'expression.npy', mmap_mode='r'))
        metadata.append(dict(np.load(source / 'metadata.npz')))
    if len({item['axis_sha256'] for item in manifests}) != 1 or any(np.any(meta['split'] > 0) for meta in metadata[1:]):
        raise ValueError('Expected the same axis and train-only additional studies')
    n_features = matrices[0].shape[1]
    matrix = np.lib.format.open_memmap(args.out / 'expression.npy', mode='w+', dtype=np.float16,
                                       shape=(sum(len(values) for values in matrices), n_features))
    start = 0
    for values in matrices:
        matrix[start:start + len(values)] = values
        start += len(values)
    matrix.flush()
    records = {'split': np.concatenate([meta['split'] for meta in metadata]),
               'study': np.repeat(np.arange(len(matrices), dtype=np.int16), [len(values) for values in matrices]),
               'measured': np.concatenate([meta.get('measured', np.ones((1, n_features), dtype=bool)) for meta in metadata])}
    for key in ('donor', 'sample', 'tissue', 'cell_type'):
        labels = [meta[key + '_names'][meta[key]] for meta in metadata]
        if key in {'donor', 'sample'}:
            labels = [np.char.add(f'{source.name}:', part) for source, part in zip(args.data, labels)]
        names, codes = np.unique(np.concatenate(labels), return_inverse=True)
        records[key] = codes.astype(np.int32)
        records[key + '_names'] = names.astype(str)
    np.savez_compressed(args.out / 'metadata.npz', **records)
    shutil.copyfile(args.data[0] / 'axis.tsv', args.out / 'axis.tsv')
    report = {'genes': n_features, 'axis_sha256': manifests[0]['axis_sha256'],
              'metadata_sha256': sha256(args.out / 'metadata.npz'), 'expression_sha256': sha256(args.out / 'expression.npy'),
              'sources': {source.name: manifest for source, manifest in zip(args.data, manifests)},
              'total_train_cells': int((records['split'] == 0).sum())}
    (args.out / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
