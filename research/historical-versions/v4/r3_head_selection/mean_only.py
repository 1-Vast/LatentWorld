"""Keep the benchmark split and readout fixed while removing covariance inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run import ALPHAS, INPUT_HASH, digest, ridge, scale


def score(prediction, truth, groups, indices):
    error = np.sqrt(np.mean((prediction[indices] - truth[indices]) ** 2, axis=1))
    by_group = {group: float(error[groups[indices] == group].mean())
                for group in sorted(set(groups[indices]))}
    return float(np.mean(list(by_group.values()))), by_group, error


def main(args):
    if digest(args.data) != INPUT_HASH:
        raise ValueError('Unexpected input data')
    match = json.loads((args.benchmark / 'result.json').read_text(encoding='utf-8'))
    if digest(args.splits) != match['split_sha256']:
        raise ValueError('Unexpected benchmark split')
    metadata = json.loads(args.splits.read_text(encoding='utf-8'))
    split, groups = np.array(metadata['split']), np.array(metadata['group'])
    train, validation, test = (np.flatnonzero(split == name) for name in ('train', 'validation', 'test'))
    with np.load(args.data) as archive:
        source = archive['source_mean']
        rna = archive['source_rna_mean']
        truth = archive['target_rna_mean']
        target = archive['target_mean'] - source
    center, spread = source[train].mean(0), scale(source[train])
    latent = (target - target[train].mean(0)) / scale(target[train])
    readout, offset = ridge(latent[train], (truth - rna)[train], match['readout_alpha'])
    features = (source - center) / spread
    candidates = []
    for alpha in ALPHAS:
        weights, bias = ridge(features[train], latent[train], alpha)
        predicted = rna + (features @ weights + bias) @ readout + offset
        valid_score = score(predicted, truth, groups, validation)[0]
        candidates.append((valid_score, alpha, weights, bias, predicted))
    validation_rmse, alpha, weights, bias, predicted = min(candidates, key=lambda row: row[0])
    test_rmse, components, errors = score(predicted, truth, groups, test)
    fused = (weights @ readout) / spread[:, None]
    fused_offset = offset + bias @ readout - center @ fused
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / 'head.npz'
    np.savez(path, weights=fused, offset=fused_offset)
    with np.load(path) as head:
        reconstructed = rna[test] + source[test] @ head['weights'] + head['offset']
    np.testing.assert_allclose(reconstructed, predicted[test], rtol=0, atol=5e-13)
    result = dict(alpha=alpha, validation_rmse=validation_rmse, test_rmse=test_rmse,
                  component_rmse=components, split_sha256=digest(args.splits), source_sha256=INPUT_HASH,
                  code_sha256=digest(Path(__file__)),
                  export_max_abs_error=float(np.max(np.abs(reconstructed - predicted[test]))))
    (args.out / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    with (args.out / 'unit_scores.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('record_index', 'unit_id', 'rmse'))
        writer.writerows((i, groups[i], error) for i, error in zip(test, errors))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'splits', 'benchmark', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    main(parser.parse_args())
