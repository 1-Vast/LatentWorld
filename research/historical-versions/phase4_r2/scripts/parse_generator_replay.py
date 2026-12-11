"""Replay frozen generators at the trained Predictor's anchor for one published Parse condition."""
import argparse
import json
import math
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from observation_data import digest
from src.world.config import WorldConfig
from src.world.model import LatentWorld


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def centered(cloud):
    return cloud - cloud.mean(1, keepdim=True)


def scores(y, truth, target_mean, bandwidth, directions):
    scale = math.sqrt(y.shape[-1])
    xy, xx, yy = (torch.cdist(a, b) / scale for a, b in ((y, truth), (y, y), (truth, truth)))
    # Matmul-based cdist can give a small nonzero distance from a vector to itself.
    xx.diagonal(dim1=-2, dim2=-1).zero_()
    yy.diagonal(dim1=-2, dim2=-1).zero_()
    residual_y, residual_truth = centered(y), centered(truth)
    cross_centered = torch.cdist(residual_y, residual_truth) / scale
    within = xx.mean((1, 2)) + yy.mean((1, 2))

    def kernel_mean(distance):
        return torch.exp(-0.5 * (distance / bandwidth).square()).mean((1, 2))

    sorted_y = (y @ directions).sort(dim=1).values
    sorted_truth = (truth @ directions).sort(dim=1).values
    return dict(energy=2 * xy.mean((1, 2)) - within,
                centered_energy=2 * cross_centered.mean((1, 2)) - within,
                mmd2=kernel_mean(xx) + kernel_mean(yy) - 2 * kernel_mean(xy),
                sliced_w1=(sorted_y - sorted_truth).abs().mean((1, 2)),
                rmse=(y.mean(1) - target_mean).square().mean(1).sqrt(),
                variance_rmse=(y.var(1, unbiased=False) - truth.var(1, unbiased=False)).square().mean(1).sqrt(),
                negative_fraction=(y < 0).float().mean((1, 2)))


def training_bandwidth(training_endpoints):
    pool = training_endpoints.flatten(0, 1)
    order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(1401))
    n = min(512, len(pool) // 2)
    a, b = order[:n].to(pool.device), order[n:2*n].to(pool.device)
    sigma = (pool[a] - pool[b]).square().mean(1).sqrt().median().item()
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('Nonpositive training RBF bandwidth')
    return sigma


def checked_weights(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Checkpoint digest mismatch for {path}')
    return torch.load(path, weights_only=True, map_location='cpu')


@torch.inference_mode()
def replay_fold(world, z, rna, observed, donors, fold, split, predictor, generator, args, seed, directions):
    started = perf_counter()
    train_names, test_names = split['train_donors'], split['test_donors']
    if (predictor['fold'] != fold or generator['fold'] != fold or
            generator['train_donors'] != train_names or generator['test_donors'] != test_names or
            set(train_names) & set(test_names) or sorted(train_names + test_names) != sorted(donors)):
        raise ValueError(f'Fold identity mismatch at fold {fold}')
    train, test = ([donors.index(d) for d in names] for names in (train_names, test_names))
    filename = f'seed_{seed}_fold_{fold}.pt'
    transition = checked_weights(args.predictor / filename, predictor['weights_sha256'])
    flow_state = checked_weights(args.distribution / filename, generator['checkpoint_sha256'])
    world.transition.load_state_dict(transition['transition'])
    world.flow.load_state_dict(flow_state['flow'])
    projection = nn.Linear(world.config.latent, world.config.width).to(z.device)
    projection.load_state_dict(flow_state['project'])
    action = transition['action'].to(z.device).expand(len(test), -1, -1)
    source = z[::2]
    valid = torch.ones(source[test].shape[:2], dtype=torch.bool, device=z.device)
    anchor = world.transition(source[test], valid, action, torch.zeros_like(action), spatial_mode='off')['mean']
    target_rna = rna[1::2]
    target_mean = target_rna[test].mean(1)
    anchor_rna = world.decoder(anchor)[:, observed]
    old_rmse = {r['donor']: r['rmse'] for r in predictor['rows'] if r['arm'] == 'structured'}
    recovered = (anchor_rna - target_mean).square().mean(-1).sqrt()
    torch.testing.assert_close(recovered.cpu(), torch.tensor([old_rmse[d] for d in test_names]),
                               rtol=5e-5, atol=1e-5)

    latent_pool = centered(z[1::2][train]).flatten(0, 1)
    covariance = torch.cov(latent_pool.T)
    cholesky = torch.linalg.cholesky(covariance + 1e-5 * torch.eye(world.config.latent, device=z.device))
    source_means = source.mean(1)
    memory = projection(source_means[test])[:, None]
    mean_memory = projection(source_means[train].mean(0, keepdim=True))[:, None].expand_as(memory)
    source_rna = rna[::2].mean(1)
    rna_anchor = source_rna[test] + (target_rna[train].mean(1) - source_rna[train]).mean(0)
    rna_pool = centered(target_rna[train]).flatten(0, 1)
    bandwidth = training_bandwidth(target_rna[train])
    rows = []
    for repeat in (71, 72, 73):
        rng = torch.Generator(device=z.device).manual_seed(repeat)
        cells = torch.randperm(target_rna.shape[1], generator=rng, device=z.device)[:128]
        truth = target_rna[test][:, cells]
        noise = torch.randn((len(test), 128, world.config.latent), generator=rng, device=z.device)
        picks = torch.randint(len(latent_pool), (len(test), 128), generator=rng, device=z.device)
        variants = {'anchor': torch.zeros_like(noise), 'gaussian': noise @ cholesky.T,
                    'empirical': latent_pool[picks], 'flow': world.flow.sample(memory, 128, 8, noise),
                    'flow_train_mean_source': world.flow.sample(mean_memory, 128, 8, noise)}
        predictions = {name: world.decoder(anchor[:, None] + centered(delta))[:, :, observed]
                       for name, delta in variants.items()}
        # The RNA reference carries its own location and is scored as an end-to-end comparator.
        predictions['rna_mean_shift_empirical'] = rna_anchor[:, None] + centered(rna_pool[picks])
        for name, y in predictions.items():
            metrics = {k: v.tolist() for k, v in scores(y, truth, target_mean, bandwidth, directions).items()}
            for i, donor in enumerate(test_names):
                rows.append(dict(donor=donor, repeat=repeat, arm=name, **{k: v[i] for k, v in metrics.items()}))
    return dict(fold=fold, train_donors=train_names, test_donors=test_names, bandwidth=bandwidth,
                predictor_sha256=predictor['weights_sha256'], flow_sha256=generator['checkpoint_sha256'],
                recovered_anchor_rmse=dict(zip(test_names, recovered.tolist())), seconds=perf_counter()-started, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('clouds', 'audit', 'models', 'predictor', 'distribution', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    audit = read_json(args.audit)
    hashes = dict(clouds_sha256=digest(args.clouds), audit_sha256=digest(args.audit))
    t0 = perf_counter()
    with np.load(args.clouds, allow_pickle=False) as archive:
        x = torch.as_tensor(archive['x'], device=device)
        observed = torch.as_tensor(archive['observed'], device=device)
        donors = archive['donors'].tolist()
    read_seconds = perf_counter() - t0
    if (x.shape != (2*len(donors), 512, len(observed)) or observed.dtype != torch.bool or
            x.dtype != torch.float32 or sorted(donors) != sorted(d for f in audit['folds'] for d in f['test_donors'])):
        raise ValueError('Cloud or cross-validation identity mismatch')
    rna = x[:, :, observed]
    directions = torch.randn((rna.shape[-1], 64), generator=torch.Generator().manual_seed(4051))
    directions = (directions / directions.norm(dim=0)).to(device)
    protocol = dict(experiment_id='R2.4-Parse-structured-anchor-replay', command=sys.argv,
                    source='same-endpoint PBS from the held-out donor', condition='single published endpoint',
                    panel='observed log1p(CP10k) in frozen Parse cloud gene order; no gene-wise rescaling',
                    estimator='Energy V-statistic with Euclidean distances divided by sqrt(measured genes)',
                    centered_energy='remove each evaluated RNA cloud mean only at scoring',
                    mmd2='biased Gaussian kernel MMD squared; sigma is median RMS distance over up to 512 disjoint training endpoint pairs, seed 1401',
                    sliced_w1='mean 1-Wasserstein distance over 64 unit-normal RNA projections, CPU seed 4051',
                    sampling='512 reference and 512 endpoint cells per donor; 128 draws per cloud, paired seeds 71/72/73; RMSE target uses all 512',
                    trained_anchor='saved structured transition and published-condition embedding; frozen encoder and decoder',
                    conditioning_ablation='same frozen Flow and anchor, replace held-out source memory with training-donor mean at inference',
                    rna_reference='own RNA mean-shift anchor plus centered empirical training endpoint residuals; same donor and cell picks as latent empirical; no clipping',
                    torch=str(torch.__version__), numpy=str(np.__version__), python=platform.python_version(),
                    device=str(device), hardware=(torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.machine()),
                    read_seconds=read_seconds, script_sha256=digest(Path(__file__)), **hashes)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf-8')
    for seed in (7, 17, 29):
        started = perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        receipt_name = f'seed_{seed}.json'
        prev_pred, prev_flow = (read_json(root / receipt_name) for root in (args.predictor, args.distribution))
        for receipt in (prev_pred, prev_flow):
            if (receipt['seed'] != seed or any(receipt[k] != v for k, v in hashes.items()) or
                    len(receipt['folds']) != len(audit['folds'])):
                raise ValueError(f'Input receipt mismatch at seed {seed}')
        if (prev_pred['checkpoint_sha256'] != prev_flow['frozen_checkpoint_sha256'] or
                prev_flow['donor_order'] != donors or prev_flow['genes'] != int(observed.sum())):
            raise ValueError(f'Representation or donor identity mismatch at seed {seed}')
        world = LatentWorld(WorldConfig.small(x.shape[-1])).to(device).eval()
        checkpoint = args.models / f'reactome_biological_anchor_{seed}' / 'best.pt'
        world.load_state_dict(checked_weights(checkpoint, prev_pred['checkpoint_sha256']))
        with torch.inference_mode():
            z = torch.cat([world.encoder(part, observed.expand_as(part))[0] for part in x.split(1)])
        folds = [replay_fold(world, z, rna, observed, donors, i, split, prev_pred['folds'][i], prev_flow['folds'][i],
                             args, seed, directions) for i, split in enumerate(audit['folds'])]
        result = dict(seed=seed, checkpoint_sha256=prev_pred['checkpoint_sha256'], folds=folds,
                      predictor_receipt_sha256=digest(args.predictor / receipt_name),
                      distribution_receipt_sha256=digest(args.distribution / receipt_name),
                      seconds=perf_counter()-started,
                      peak_gpu_bytes=(torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None))
        (args.out / receipt_name).write_text(json.dumps(result, allow_nan=False, indent=2) + '\n', encoding='utf-8')
        print(f'Finished seed {seed}: {sum(len(f["rows"]) for f in folds)} paired score rows.', flush=True)


if __name__ == '__main__':
    main()
