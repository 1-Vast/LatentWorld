"""Compare uniform and distance-weighted one-hop aggregation on the frozen brain splits."""
import argparse
import json
from pathlib import Path

import numpy as np

from observation_data import digest
from spatial_matched import read_data


def run(args):
    section, _, coords, genes, raw, _ = read_data(args.data)
    receipt = json.loads((args.graphs / 'receipt.json').read_text())
    if digest(args.data) != receipt['data_sha256']:
        raise ValueError('Different spatial input from the frozen graph receipt')
    names = receipt['section_order']
    rows = []
    for mask in receipt['mask_manifest']:
        graph_file = args.graphs / mask['graph_file']
        if digest(graph_file) != mask['graph_sha256']:
            raise ValueError('Frozen graph file hash mismatch')
        hidden = np.flatnonzero(np.isin(genes, mask['hidden_genes']))
        keep = np.setdiff1d(np.arange(len(genes)), hidden)
        expression = np.log1p(1e3 * raw / raw[:, keep].sum(1, keepdims=True).clip(min=1)).astype(np.float64)
        responses, predictors = [], {'uniform': [], 'distance_weighted': []}
        with np.load(graph_file, allow_pickle=False) as graphs:
            for i, name in enumerate(names):
                centers, near = (graphs[f's{i}_{key}'] for key in ('center', 'actual'))
                if not ((section[centers] == name).all() and (section[near] == name).all()):
                    raise ValueError('Graph contains cross-section edges')
                distances = np.linalg.norm(coords[near] - coords[centers, None], axis=2)
                weights = 1 / (1 + distances / np.maximum(distances[:, -1:], 1e-6))
                weights /= weights.sum(1, keepdims=True)
                neighbors = expression[near[:, :, None], hidden]
                aggregate = {'uniform':neighbors.mean(1),
                             'distance_weighted':np.einsum('ij,ijk->ik', weights, neighbors)}
                for arm, features in aggregate.items():
                    predictors[arm].append(np.column_stack((expression[centers][:, keep], features)))
                responses.append(expression[centers][:, hidden])
        for fold, name in enumerate(names):
            train_sections = [i for i in range(len(names)) if i != fold]
            target = np.concatenate([responses[i] for i in train_sections])
            level = target.mean(0)
            for arm, matrices in predictors.items():
                train = np.concatenate([matrices[i] for i in train_sections])
                center, scale = train.mean(0), train.std(0).clip(min=1e-4)
                train = (train - center) / scale
                test = (matrices[fold] - center) / scale
                gram = train.T @ train + 0.01 * len(train) * np.eye(train.shape[1])
                prediction = test @ np.linalg.solve(gram, train.T @ (target - level)) + level
                rows.append(dict(seed=mask['seed'], section=name, arm=arm, cells=len(prediction),
                                 rmse=float(np.square(prediction - responses[fold]).mean() ** 0.5)))
    result = dict(rows=rows, data_sha256=receipt['data_sha256'],
                  graph_receipt_sha256=digest(args.graphs / 'receipt.json'), script_sha256=digest(Path(__file__)),
                  ridge_penalty_per_training_row=0.01, weight='1 / (1 + edge_distance / farthest_neighbor_distance)')
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ('data', 'graphs', 'out'):
        cli.add_argument(f'--{option}', type=Path, required=True)
    run(cli.parse_args())
