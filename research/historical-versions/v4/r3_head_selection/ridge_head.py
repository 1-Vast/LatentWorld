"""Export and replay the selected affine population forecast as a NumPy head."""
import argparse
import json
from pathlib import Path

import numpy as np

def moments(source_mean, source_covariance):
    row, col = np.triu_indices(8)
    return np.concatenate((source_mean, source_covariance[..., row, col]), axis=-1)


def predict(artifact, source_mean, source_covariance, source_rna_mean):
    features = moments(source_mean, source_covariance)
    return source_rna_mean + features @ artifact['weights'] + artifact['offset']


def export(data, train, alpha):
    from run import ridge, scale

    features = moments(data['source_mean'][train], data['source_covariance'][train])
    latent_delta = data['target_mean'][train] - data['source_mean'][train]
    rna_delta = data['target_rna_mean'][train] - data['source_rna_mean'][train]
    center, spread = features.mean(0), scale(features)
    latent = (latent_delta - latent_delta.mean(0)) / scale(latent_delta)
    weights, bias = ridge((features - center) / spread, latent, alpha)
    readout, offset = ridge(latent, rna_delta, .1)
    fused_weights = (weights @ readout) / spread[:, None]
    return {'weights': fused_weights, 'offset': offset + bias @ readout - center @ fused_weights}


if __name__ == '__main__':
    from run import INPUT_HASH, digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = json.loads((args.results / 'result.json').read_text(encoding='utf-8'))
    if digest(args.data) != INPUT_HASH or digest(args.splits) != result['split_sha256']:
        raise ValueError('Input provenance does not match the benchmark')
    selected, = [row for row in result['results'] if row['arm'] == 'latent_ridge']
    split = np.asarray(json.loads(args.splits.read_text(encoding='utf-8'))['split'])
    train, test = split == 'train', split == 'test'
    with np.load(args.data) as data, np.load(args.results / 'predictions.npz') as result:
        artifact = export(data, train, selected['choice'])
        endpoint_inputs = tuple(data[name][test] for name in ('source_mean', 'source_covariance', 'source_rna_mean'))
        expected = result['latent_ridge_0']
        actual = predict(artifact, *endpoint_inputs)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-13)
        with args.out.open('xb') as stream:
            np.savez(stream, **artifact)
    with np.load(args.out) as artifact:
        actual = predict(artifact, *endpoint_inputs)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-13)
        print(f'Checked {len(actual)} exported predictions; max error {np.max(np.abs(actual - expected)):.3g}')
