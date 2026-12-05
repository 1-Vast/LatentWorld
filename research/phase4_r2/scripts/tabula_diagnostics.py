"""Reconstruct the frozen Tabula test cells and audit withheld measured expression."""
import argparse
import csv
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.world.config import WorldConfig
from src.world.model import LatentWorld
from tabula_static_smoke import AutoEncoder


ARMS = ('PCA', 'r22_ae', 'r22_jepa', 'r22_random_anchor',
        'reactome_biological_anchor', 'reactome_random_anchor')


def sha_file(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def axis_stats(truth, prediction, support, axis):
    """Population moments and Pearson r using the same measured entries on both sides."""
    count = support.sum(axis=axis)
    denom = np.where(count, count, np.nan)
    mx = truth.sum(axis=axis, dtype=np.float64, where=support) / denom
    my = prediction.sum(axis=axis, dtype=np.float64, where=support) / denom
    dx = np.where(support, truth - np.expand_dims(mx, axis), 0.)
    dy = np.where(support, prediction - np.expand_dims(my, axis), 0.)
    vx = np.square(dx).sum(axis=axis) / denom
    vy = np.square(dy).sum(axis=axis) / denom
    std = np.sqrt(vx * vy)
    cov = (dx * dy).sum(axis=axis) / denom
    r = np.divide(cov, std, out=np.full_like(std, np.nan), where=(count >= 2) & (std > 0))
    mse = np.square(truth - prediction, dtype=np.float64).sum(axis=axis, where=support) / denom
    return dict(n=count, pearson=np.clip(r, -1., 1.), target_mean=mx, pred_mean=my,
                target_var=vx, pred_var=vy, rmse=np.sqrt(mse))


def axis_output(writer, ids, stats, key, summary):
    for identity, values in zip(ids, zip(*stats.values())):
        writer.writerow((*key, *identity, *(v if np.isfinite(v) else '' for v in values)))
    corr = stats['pearson'][np.isfinite(stats['pearson'])]
    summary['n_pearson'] = len(corr)
    summary['pearson_mean'] = float(corr.mean()) if len(corr) else None
    summary['pearson_median'] = float(np.median(corr)) if len(corr) else None
    for moment in ('mean', 'var'):
        present = stats['n'] > 0
        target, pred = (stats[name + '_' + moment][present] for name in ('target', 'pred'))
        summary['target_' + moment + '_avg'] = float(target.mean())
        summary['pred_' + moment + '_avg'] = float(pred.mean())
        summary[moment + '_rmse'] = float(np.mean((pred - target) ** 2) ** .5)


def latent_rank(z):
    centered = z.astype(np.float64) - z.mean(0, dtype=np.float64)
    eig = np.maximum(np.linalg.eigvalsh(centered.T @ centered), 0)
    if not eig.sum():
        return 0.
    prob = eig[eig > 0] / eig.sum()
    return float(np.exp(-(prob * np.log(prob)).sum()))


def linear_cka(a, b):
    a = a.astype(np.float64) - a.mean(0, dtype=np.float64)
    b = b.astype(np.float64) - b.mean(0, dtype=np.float64)
    denom = np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)
    return float(np.square(a.T @ b).sum() / denom) if denom else None


def write_table(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def predictor(arm, seed, args, train, train_mean, gene_groups, data_sha):
    matrix = None
    if arm == 'PCA':
        # Reproduce the CPU randomized PCA fit used by tabula_static_smoke.py.
        torch.manual_seed(seed)
        _, _, v = torch.pca_lowrank(train - train_mean, q=24, center=False)
        basis = v.to(args.device)
        info = {'fit': 'torch.pca_lowrank(q=24, center=False) on centered training cells',
                'basis_sha256': sha256(v.contiguous().numpy().tobytes()).hexdigest()}
    else:
        root = args.reactome_models if arm.startswith('reactome_') else args.models
        directory = root / f'{arm}_{seed}'
        receipt = json.loads((directory / 'receipt.json').read_text(encoding='utf-8'))
        if (receipt['seed'], receipt['arm'], receipt['data_sha256']) != (seed, arm.split('_', 1)[1], data_sha):
            raise ValueError(f'Checkpoint receipt disagrees with arm, seed or data digest in {directory}')
        path = directory / 'best.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        if arm == 'r22_ae':
            model = AutoEncoder(train.shape[1], **receipt['model_config'])
        else:
            config = WorldConfig(**receipt['model_config'])
            matrix = state['encoder.programs.matrix']
            if not torch.equal(state['encoder.gene_groups'], gene_groups):
                raise ValueError(f'Computational masking groups differ in {directory}')
            model = LatentWorld(config, gene_groups=gene_groups, program_matrix=matrix)
        model.load_state_dict(state, strict=True)
        model.to(args.device).eval()
        info = {'checkpoint': str(path), 'checkpoint_sha256': sha_file(path),
                'receipt_sha256': sha_file(directory / 'receipt.json'), 'best_step': receipt['best_step'],
                'prior_full_rmse': receipt['test_rmse']}
        if matrix is not None:
            info['program_buffer_sha256'] = sha256(matrix.contiguous().numpy().tobytes()).hexdigest()
            info['program_nonzero_per_column'] = matrix.count_nonzero(0).tolist()
    mean = train_mean.to(args.device)
    groups = gene_groups.to(args.device)

    def predict(x, hide):
        if arm in ('PCA', 'r22_ae'):
            if hide is not None:
                x = torch.where(hide[:, groups], mean, x)
            if arm == 'PCA':
                z = (x - mean) @ basis
                return z, z @ basis.T + mean
            z = model.encoder(x)
        else:
            measured = torch.ones_like(x[None], dtype=torch.bool)
            z = model.encoder(x[None], measured, None if hide is None else hide[None])[0][0]
        return z, model.decoder(z)

    return predict, info


@torch.inference_mode()
def evaluate(args, out):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with np.load(args.data, allow_pickle=False) as data:
        x, roles = data['x'], data['role'].astype(str)
        donors, samples = (data[k].astype(str) for k in ('donor', 'sample'))
        row_ids, genes = data['row'], data['genes'].astype(str)
    if set(roles) != {'train', 'val', 'test'} or not np.isfinite(x).all():
        raise ValueError('Expected three frozen splits and a finite, entirely measured gene panel')
    for ids in (donors, samples):
        if any(len(set(roles[ids == label])) != 1 for label in set(ids)):
            raise ValueError('Donor or sample overlaps a split')
    if len(set(row_ids)) != len(row_ids) or len(set(genes)) != len(genes):
        raise ValueError('Duplicate source cell or gene identifier')
    test_rows = roles == 'test'
    train = torch.from_numpy(x[roles == 'train']).float()
    test = torch.from_numpy(x[test_rows]).float()
    del x
    truth = test.numpy()
    mean = train.mean(0)
    n_groups = WorldConfig.small(len(genes)).groups
    groups = torch.arange(len(genes)) * n_groups // len(genes)
    hide = torch.rand(len(test), n_groups, generator=torch.Generator().manual_seed(args.mask_seed)) < .15
    hide[hide.all(1), 0] = False  # training always retains at least one measured group
    hidden = hide[:, groups]
    if not hidden.any():
        raise ValueError('No measured entries were selected for masked evaluation')
    supports = {'full': np.ones(truth.shape, dtype=bool), 'masked': hidden.numpy()}
    data_sha = sha_file(args.data)
    rows, pairs, runs = [], [], []
    field_names = ['n', 'pearson', 'target_mean', 'pred_mean', 'target_var', 'pred_var', 'rmse']
    prefix = ['arm', 'seed', 'mode']
    gene_ids = list(zip(genes))
    cell_ids = list(zip(row_ids[test_rows], donors[test_rows], samples[test_rows]))
    with gzip.open(out / 'per_gene.csv.gz', 'wt', encoding='utf-8', newline='', compresslevel=3) as gf, \
            gzip.open(out / 'per_cell.csv.gz', 'wt', encoding='utf-8', newline='', compresslevel=3) as cf:
        gene_writer, cell_writer = csv.writer(gf), csv.writer(cf)
        gene_writer.writerow(prefix + ['gene'] + field_names)
        cell_writer.writerow(prefix + ['source_row', 'donor', 'sample'] + field_names)
        for arm in ARMS:
            vectors = {}
            for seed in args.seeds:
                predict, info = predictor(arm, seed, args, train, mean, groups, data_sha)
                for mode, support in supports.items():
                    predictions, states = [], []
                    max_dz = max_dy = 0.
                    for start in range(0, len(test), args.batch):
                        end = start + args.batch
                        raw = test[start:end].to(args.device)
                        mask = hide[start:end].to(args.device) if mode == 'masked' else None
                        z, y = predict(raw, mask)
                        if mask is not None:
                            altered = torch.where(hidden[start:end].to(args.device), raw + 17., raw)
                            z2, y2 = predict(altered, mask)
                            if not torch.isfinite(z2).all() or not torch.isfinite(y2).all():
                                raise ValueError(f'Nonfinite perturbed output for {arm} seed {seed}')
                            max_dz = max(max_dz, (z2 - z).abs().max().item())
                            max_dy = max(max_dy, (y2 - y).abs().max().item())
                        states.append(z.cpu())
                        predictions.append(y.cpu())
                    pred, z = torch.cat(predictions).numpy(), torch.cat(states).numpy()
                    if not np.isfinite(pred).all() or not np.isfinite(z).all():
                        raise ValueError(f'Nonfinite output for {arm} seed {seed}')
                    vectors[seed, mode] = z
                    rmse = np.sqrt(np.square(pred - truth, dtype=np.float64).mean(where=support))
                    row = dict(arm=arm, seed=seed, mode=mode, n_scored=int(support.sum()),
                               rmse=float(rmse), effective_rank=latent_rank(z))
                    for label, axis, writer, ids in (('gene', 0, gene_writer, gene_ids), ('cell', 1, cell_writer, cell_ids)):
                        detail = {}
                        axis_output(writer, ids, axis_stats(truth, pred, support, axis), (arm, seed, mode), detail)
                        row.update({label + '_' + k: v for k, v in detail.items()})
                    rows.append(row)
                    if mode == 'masked':
                        info.update(hidden_perturb_max_latent_delta=max_dz, hidden_perturb_max_pred_delta=max_dy,
                                    hidden_perturb_invariant=(max_dz == 0. and max_dy == 0.))
                    elif 'prior_full_rmse' in info:
                        info['full_rmse_minus_prior'] = float(rmse - info['prior_full_rmse'])
                runs.append(dict(arm=arm, seed=seed, **info))
                print(json.dumps(runs[-1]), flush=True)
            for s1, s2 in combinations(args.seeds, 2):
                for mode in supports:
                    pairs.append(dict(arm=arm, mode=mode, seed_a=s1, seed_b=s2, n_cells=len(test),
                                      linear_cka=linear_cka(vectors[s1, mode], vectors[s2, mode])))
    write_table(out / 'summary.csv', rows, rows[0].keys())
    write_table(out / 'seed_stability.csv', pairs, ['arm', 'mode', 'seed_a', 'seed_b', 'n_cells', 'linear_cka'])
    receipt = dict(data=str(args.data), data_sha256=data_sha, script_sha256=sha_file(Path(__file__)),
                   torch=str(torch.__version__), numpy=np.__version__, device=args.device, batch=args.batch,
                   split='test', split_cell_counts={r: int((roles == r).sum()) for r in sorted(set(roles))},
                   test_donors=sorted(set(donors[test_rows].tolist())), n_genes=len(genes),
                   n_groups=n_groups, mask_seed=args.mask_seed, mask_rate=.15,
                   hidden_group_mask_sha256=sha256(hide.numpy().tobytes()).hexdigest(),
                   n_hidden=int(hidden.sum()), fraction_hidden=float(hidden.numpy().mean()),
                   n_cells_with_hidden=int(hide.any(1).sum()), seeds=args.seeds,
                   support='Dense measured panel including zeros. Full scores all entries. Masked scores only withheld entries.',
                   mask='One fixed per-cell Bernoulli computational-group draw shared by all arms and seeds. All-hidden rows retain group zero.',
                   masking_by_arm='JEPA uses its training-time group hide interface. AE and PCA fill withheld entries with training gene means. AE was trained on complete inputs.',
                   leakage_test='Add 17 to all withheld raw values before invoking the same masking adapter. Compare all latent and decoded coordinates.',
                   moments='Population variance (ddof=0). Per-axis Pearson requires at least two observations and positive variance on both sides. Empty CSV entries are undefined.',
                   stability='Centered linear CKA on identical test rows. Effective rank is exp(entropy) of normalized latent covariance eigenvalues.',
                   runs=runs)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--reactome-models', type=Path, help='Defaults to --models')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[7, 17, 29])
    parser.add_argument('--mask-seed', type=int, default=42071)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.batch < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Batch size must be positive and seeds must be unique')
    if args.out.exists():
        parser.error(f'Output directory already exists: {args.out}')
    args.reactome_models = args.reactome_models or args.models
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix='.tabula-diagnostics-') as work:
        out = Path(work) / 'result'
        out.mkdir()
        evaluate(args, out)
        out.rename(args.out)
