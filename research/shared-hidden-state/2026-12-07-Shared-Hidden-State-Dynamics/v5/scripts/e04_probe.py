"""Fit independent current-observation readers on real sample bags."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from e04_model import MaskedCellEncoder
from e04_train import evaluate, moments, split_indices
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def bags(meta, size, seed=66302):
    rng = np.random.default_rng(seed)
    records = []
    for sample in np.unique(meta['sample'][meta['split'] >= 0]):
        rows = np.flatnonzero((meta['sample'] == sample) & (meta['split'] >= 0))
        for tissue in np.unique(meta['tissue'][rows]):
            group = rows[meta['tissue'][rows] == tissue]
            if len(group) >= 2 * size:
                records.append(rng.choice(group, 2 * size, replace=False))
    return np.array(records).reshape(-1, 2, size)


def programs(path, axis_path):
    with axis_path.open(encoding='utf-8') as handle:
        gene_ids = {row['ensembl']: int(row['index']) for row in csv.DictReader(handle, delimiter='\t')}
    payload = json.loads(path.read_text(encoding='utf-8'))
    return {name: [gene_ids[gene] for gene in entries if gene in gene_ids] for name, entries in payload.items()
            if sum(gene in gene_ids for gene in entries) >= 4}


@torch.inference_mode()
def pca_full(matrix, rows, mean, scale):
    location = torch.as_tensor(mean, dtype=torch.float32, device='cuda')
    spread = torch.as_tensor(scale, dtype=torch.float32, device='cuda')
    covariance = torch.zeros((matrix.shape[1], matrix.shape[1]), device='cuda', dtype=torch.float64)
    for block in np.array_split(np.sort(rows), (len(rows)+8191)//8192):
        values = (torch.as_tensor(matrix[block], device='cuda').float() - location) / spread
        covariance += (values.T @ values).double()
    _, vectors = torch.linalg.eigh(covariance / len(rows))
    return vectors[:, -64:].cpu().numpy()


def rmse(x, y):
    return float(np.sqrt(np.mean((x-y)**2)))


def ridge(z, y, train, val):
    z = z.astype(np.float64)
    y = y.astype(np.float64)
    scaler = StandardScaler().fit(z[train])
    scaled = scaler.transform(z)
    models = [Ridge(alpha=alpha).fit(scaled[train], y[train]) for alpha in (.01, .1, 1, 10, 100)]
    selected = min(models, key=lambda model: rmse(model.predict(scaled[val]), y[val]))
    return selected.alpha, selected.predict(scaled)


def set_predictions(z, y, train, val, seed):
    device = 'cuda'
    torch.manual_seed(seed)
    norm = StandardScaler().fit(z[train].reshape(-1, z.shape[-1]))
    values = torch.as_tensor((z - norm.mean_) / norm.scale_, dtype=torch.float32, device=device)
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    element = torch.nn.Sequential(torch.nn.Linear(z.shape[-1], 48), torch.nn.GELU(), torch.nn.Linear(48, 32)).to(device)
    head = torch.nn.Linear(32, y.shape[-1]).to(device)
    opt = torch.optim.AdamW([*element.parameters(), *head.parameters()], lr=.003)
    mask_train = torch.as_tensor(train, device=device)
    best = float('inf')
    for step in range(200):
        pred = head(element(values[mask_train]).mean(dim=-2))
        loss = (pred-target[mask_train]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 10 == 9:
            with torch.no_grad():
                pred = head(element(values).mean(dim=-2)).cpu().numpy()
            error = rmse(pred[val], y[val])
            if error < best:
                result, best = pred, error
    return result


def summarize(z, pair_split, donors, tissue, y_program, y_composition, labels, seed):
    avg = z.mean(axis=-2)
    variance = z.var(axis=-2, ddof=1)
    train, val, test = [np.repeat(pair_split == split, 2) for split in range(3)]
    pooled = {'mean': avg, 'mean_shrunk_sd': np.concatenate((avg, np.sqrt(.8 * variance + .2 * variance[pair_split == 0].mean(axis=(0, 1)))), axis=-1)}
    train_bag_sd = avg[pair_split == 0].std(axis=(0, 1)).clip(1e-3)
    distances = np.mean(np.square((avg[:, 0] - avg[:, 1]) / train_bag_sd), axis=-1)
    perm = np.random.default_rng(719).permutation(np.flatnonzero(pair_split == 2))
    permuted = np.mean(np.square((avg[perm, 0] - avg[np.roll(perm, 1), 1]) / train_bag_sd))
    output = {'test_same_sample_distance': float(distances[pair_split == 2].mean()), 'test_mismatched_sample_distance': float(permuted), 'readers': {}}
    strata = np.rec.fromarrays([donors[::2], tissue])
    same_donor_tissue = []
    rng = np.random.default_rng(719)
    for group in np.unique(strata[pair_split == 2]):
        rows = np.flatnonzero((strata == group) & (pair_split == 2))
        if len(rows) > 1:
            order = rng.permutation(rows)
            same_donor_tissue.extend(zip(order, np.roll(order, 1)))
    if same_donor_tissue:
        start, end = np.array(same_donor_tissue).T
        output['test_same_donor_tissue_control'] = {
            'groups': len(start), 'within_sample_distance': float(distances[start].mean()),
            'mismatched_sample_distance': float(np.mean(np.square((avg[start, 0] - avg[end, 1]) / train_bag_sd)))}
    z_array = z.reshape(-1, *z.shape[2:])
    for key, y in [('program', y_program), ('composition', y_composition)]:
        null = y[train].mean(axis=0)
        rows = {}
        for pooling, values in pooled.items():
            flat = values.reshape(-1, values.shape[-1])
            alpha, pred = ridge(flat, y, train, val)
            rows[pooling] = {'ridge_alpha': alpha, 'test_rmse': rmse(pred[test], y[test]),
                             'test_by_donor_rmse': {str(donor): rmse(pred[donors == donor], y[donors == donor])
                                                   for donor in np.unique(donors[test]) if np.any(donors == donor)},
                             'test_by_target_rmse': dict(zip(labels[key], np.sqrt(np.mean((pred[test] - y[test])**2, axis=0)).tolist()))}
        pred = set_predictions(z_array, y, train, val, seed)
        rows['learned_set_mean'] = {'test_rmse': rmse(pred[test], y[test])}
        rows['training_target_mean'] = {'test_rmse': rmse(null, y[test])}
        output['readers'][key] = rows
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--programs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoints', nargs='*', default=['a2-full-s19'])
    parser.add_argument('--pca-full', action='store_true')
    parser.add_argument('--external', type=Path)
    parser.add_argument('--external-only', action='store_true')
    parser.add_argument('--bag-size', type=int, default=32)
    parser.add_argument('--write-external-input', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device('cuda')
    meta = dict(np.load(args.data / 'metadata.npz'))
    matrix = np.load(args.data / 'expression.npy', mmap_mode='r')
    members = bags(meta, args.bag_size)
    pair_split = meta['split'][members[:, 0, 0]]
    donors = np.repeat(meta['donor_names'][meta['donor'][members[:, 0, 0]]], 2)
    tissue = meta['tissue'][members[:, 0, 0]]
    raw_z = matrix[members.reshape(-1)].astype(np.float32)
    program_genes = programs(args.programs, args.data / 'axis.tsv')
    raw_program = np.stack([raw_z[:, genes].mean(axis=-1) for genes in program_genes.values()], axis=-1)
    y_program = raw_program.reshape(len(members), 2, args.bag_size, -1).mean(axis=2)[:, ::-1].reshape(len(members) * 2, -1)
    types = meta['cell_type'][members]
    labels = {'program': list(program_genes), 'composition': meta['cell_type_names'].tolist()}
    composition = np.eye(len(labels['composition']), dtype=np.float32)[types].mean(axis=-2)
    y_composition = composition[:, ::-1].reshape(len(members)*2, -1)
    if args.write_external_input:
        import anndata
        import pandas as pd
        from scipy.sparse import csr_matrix
        with (args.data / 'axis.tsv').open(encoding='utf-8') as handle:
            axis = list(csv.DictReader(handle, delimiter='\t'))
        symbols = [r['symbol'] for r in axis]
        if len(set(symbols)) != len(axis):
            raise ValueError('Ambiguous external panel symbols')
        features = pd.DataFrame({'gene_name': symbols}, index=[r['ensembl'] for r in axis])
        anndata.AnnData(csr_matrix(raw_z), var=features).write_h5ad(args.write_external_input)
        return
    result = {'bag_size': args.bag_size, 'groups_in_train_validation_test': np.bincount(pair_split).tolist(),
              'programs': {key: len(genes) for key, genes in program_genes.items()}, 'arms': {}}
    fixed_stats = np.load(args.results / 'a2-full-s19' / 'train_rows.npy')
    mean, scale = moments(matrix, fixed_stats)
    pca_rows = fixed_stats[:100000]
    pca = PCA(n_components=64, svd_solver='randomized', random_state=19).fit((matrix[pca_rows].astype(np.float32) - mean.astype(np.float32)) / scale.astype(np.float32))
    test_rows = split_indices(meta, 2, 20261208, 12288)
    tags = [] if args.external_only else ['pca', 'random-19', 'random-37', 'random-73', *args.checkpoints]
    if args.pca_full:
        tags.insert(1, 'pca-full')
    if args.external:
        tags.append('se600m')
    for tag in tags:
        checkpoint_name, _, state_kind = tag.partition('~')
        if tag == 'pca':
            z = pca.transform((raw_z - mean) / scale).astype(np.float32)
            static = None
        elif tag == 'pca-full':
            z = (((raw_z - mean) / scale) @ pca_full(matrix, fixed_stats, mean, scale)).astype(np.float32)
            static = None
        elif tag == 'se600m':
            z = np.load(args.external).astype(np.float32)
            static = None
        else:
            if tag.startswith('random-'):
                torch.manual_seed(int(tag.split('-', 1)[1]))
                model = MaskedCellEncoder(genes=matrix.shape[1]).to(device)
                model.mean.copy_(torch.as_tensor(mean, device=device))
                model.scale.copy_(torch.as_tensor(scale, device=device))
            else:
                checkpoint = torch.load(args.results / checkpoint_name / 'latest.pt', map_location='cpu', weights_only=False)
                model = MaskedCellEncoder(**checkpoint['config']).to(device)
                model.load_state_dict(checkpoint['model'])
            model.eval()
            with torch.inference_mode():
                generator = torch.Generator(device=device).manual_seed(9651)
                chunks = []
                for block in np.array_split(raw_z, (len(raw_z) + 1023) // 1024):
                    hidden = model.features(torch.as_tensor(block, device=device))
                    values = hidden if state_kind == 'h' else model.state(hidden)
                    if state_kind == 'sample':
                        sd = (0.5 * model.logvar(hidden).clamp(-8, 5)).exp()
                        values = values + sd * torch.randn(values.shape, device=device, generator=generator)
                    chunks.append(values.cpu().numpy())
                z = np.concatenate(chunks)
            static = evaluate(model, matrix, test_rows, 640, device)
        states = z.reshape(len(members), 2, args.bag_size, -1)
        summary = summarize(states, pair_split, donors, tissue, y_program, y_composition, labels, 19)
        summary['static_test'] = static
        result['arms'][tag] = summary
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(tag, summary['test_same_sample_distance'], {key: val['mean']['test_rmse'] for key, val in summary['readers'].items()}, flush=True)


if __name__ == '__main__':
    main()
