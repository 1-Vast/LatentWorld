"""Replayable single/multiple GPU masked training with a donor-held-out atlas split."""
import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from torch.nn.parallel import DistributedDataParallel
from e04_model import MaskedCellEncoder


def split_indices(metadata, split, seed, cap=None):
    ids = np.flatnonzero(metadata['split'] == split)
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(ids[metadata['donor'][ids] == donor]) for donor in np.unique(metadata['donor'][ids])]
    # Preserve donor proportions and ensure each size arm is a nested subset.
    ranks = np.concatenate([(np.arange(len(group)) + rng.random(len(group))) / len(group) for group in groups])
    return np.concatenate(groups)[np.argsort(ranks)][:cap]


def moments(x, train, study=None, measured=None):
    total = np.zeros(x.shape[1], dtype=np.float64)
    squares = np.zeros_like(total)
    for ids in np.array_split(np.sort(train), math.ceil(len(train) / 2048)):
        values = x[ids].astype(np.float32)
        total += values.sum(axis=0, dtype=np.float64)
        squares += np.square(values).sum(axis=0, dtype=np.float64)
    counts = len(train) if study is None else np.bincount(study[train], minlength=len(measured)) @ measured
    mean = total / np.maximum(counts, 1)
    return mean, np.sqrt(np.maximum(squares / np.maximum(counts, 1) - mean ** 2, 0)).clip(0.15)


class Sampler:
    def __init__(self, ids, metadata, batch, seed):
        self.ids = ids
        self.batch = batch
        self.sequential = int(batch * 0.8)
        self.seed = seed
        self.epoch = -1
        self.by_donor = []
        for donor in np.unique(metadata['donor'][ids]):
            donor_ids = ids[metadata['donor'][ids] == donor]
            self.by_donor.append([donor_ids[metadata['sample'][donor_ids] == sample] for sample in np.unique(metadata['sample'][donor_ids])])

    def at(self, step):
        offset = step * self.sequential
        epoch, start = divmod(offset, len(self.ids))
        if epoch != self.epoch:
            self.order = np.random.default_rng(self.seed + epoch).permutation(self.ids)
            self.epoch = epoch
        ordinary = self.order[start:start + self.sequential]
        if len(ordinary) < self.sequential:
            self.order = np.random.default_rng(self.seed + epoch + 1).permutation(self.ids)
            self.epoch += 1
            ordinary = np.concatenate((ordinary, self.order[:self.sequential - len(ordinary)]))
        rng = np.random.default_rng([self.seed, step])
        balanced = []
        for donor in rng.integers(len(self.by_donor), size=self.batch - len(ordinary)):
            samples = self.by_donor[donor]
            cells = samples[rng.integers(len(samples))]
            balanced.append(cells[rng.integers(len(cells))])
        return rng.permutation(np.concatenate((ordinary, balanced)))


def isolated_view(x, visible):
    expression = x.expm1().masked_fill(~visible, 0)
    library = expression.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return (expression * (4000 / library)).log1p()


def tensor(matrix, ids, device):
    return torch.as_tensor(matrix[ids], device=device).float()


def reconstruction_loss(error, visible, available, world):
    masked = ~visible if available is None else available & ~visible
    counts = torch.stack((masked.sum(), visible.sum()))
    if world > 1:
        dist.all_reduce(counts)
    sums = torch.stack(((error * masked).sum(), (error * visible).sum()))
    masked_error, observed_error = sums * world / counts.clamp_min(1)
    return masked_error + 0.15 * observed_error


def dispersion_loss(context, world):
    if world > 1:
        # Backward sums the gathered gradients before DDP averages parameter gradients.
        context = torch.cat(all_gather(context))
    dispersion = torch.sqrt(context.var(dim=0, correction=0) + 1e-4)
    return torch.relu(0.5 - dispersion).mean()


@torch.inference_mode()
def evaluate(model, matrix, ids, batch, device):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(644451)
    sums = torch.zeros(7, device=device, dtype=torch.float64)
    states = []
    for rows in np.array_split(ids, math.ceil(len(ids) / batch)):
        x = tensor(matrix, rows, device)
        visible = torch.rand(x.shape, device=device, generator=generator) >= 0.4
        target = model.standardized(x)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            masked, _, _ = model(x, visible)
            full, z, divergence = model(x)
        missing = ~visible
        sums += torch.stack(((masked - target).square()[missing].sum(), target.square()[missing].sum(),
                             ((masked - target) * model.scale).square()[missing].sum(),
                             ((full - target) * model.scale).square().sum(), missing.sum(),
                             torch.tensor(x.numel(), device=device), divergence * len(x)))
        states.append(z)
    states = torch.cat(states)
    centered = states - states.mean(dim=0)
    variance = centered.square().mean(dim=0)
    eig = torch.linalg.eigvalsh(centered.T @ centered / len(ids)).clamp_min(0)
    p = eig / eig.sum().clamp_min(1e-12)
    sse_mask, sse_mean, raw_mask, raw_full, nmask, nfull, kl = sums.tolist()
    return {'validation_cells': len(ids), 'mask_norm_mse': sse_mask / nmask, 'mask_mean_norm_mse': sse_mean / nmask,
            'mask_r2': 1 - sse_mask / sse_mean, 'mask_log1p_rmse': math.sqrt(raw_mask / nmask),
            'full_log1p_rmse': math.sqrt(raw_full / nfull), 'effective_rank': (-torch.special.xlogy(p, p).sum()).exp().item(),
            'active_units_var_001': int((variance > .01).sum()), 'mean_latent_variance': variance.mean().item(), 'kl_per_latent': kl / len(ids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--schedule-steps', type=int, default=5000)
    parser.add_argument('--steps-per-eval', type=int, default=500)
    parser.add_argument('--batch', type=int, default=640)
    parser.add_argument('--validation-cells', type=int, default=12288)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--latent', type=int, default=64)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--seed', type=int, default=19)
    parser.add_argument('--train-cap', type=int)
    parser.add_argument('--mode', choices=('dense', 'ae', 'vae', 'jepa'), default='ae')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--cpu-check', action='store_true', help='Run the small DDP check on CPU with Gloo')
    args = parser.parse_args()
    if args.steps > args.schedule_steps:
        parser.error('--steps must not exceed --schedule-steps')
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if args.batch % world:
        parser.error('--batch must be divisible by DDP world size')
    if args.cpu_check and args.train_cap is None:
        parser.error('--cpu-check requires --train-cap')
    device = torch.device('cpu' if args.cpu_check else f'cuda:{local_rank}')
    if not args.cpu_check:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('gloo' if args.cpu_check else 'nccl')
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    args.out.mkdir(parents=True, exist_ok=True)
    definition = {k: v for k, v in vars(args).items()
                  if k not in {'steps', 'data', 'out', 'resume', 'steps_per_eval', 'cpu_check'}}
    if args.cpu_check:
        definition['cpu_check'] = True
    if world > 1:
        definition['reconstruction_reduction'] = 'global_gene_count'
        if args.mode == 'jepa':
            definition['dispersion_reduction'] = 'global_batch'
    manifest = json.loads((args.data / 'manifest.json').read_text(encoding='utf-8'))
    data_fingerprints = {key: manifest[key] for key in ('axis_sha256', 'metadata_sha256', 'expression_sha256')}
    matrix = np.load(args.data / 'expression.npy', mmap_mode='r')
    meta = dict(np.load(args.data / 'metadata.npz'))
    measured = torch.as_tensor(meta['measured'], device=device) if 'study' in meta else None
    train = split_indices(meta, 0, 20261208, args.train_cap)
    validation = split_indices(meta, 1, 20261208, args.validation_cells)
    if args.smoke:
        train = train[:args.batch]
        validation = train
    model_config = dict(genes=matrix.shape[1], width=args.width, latent=args.latent, depth=args.depth, mode=args.mode)
    model = MaskedCellEncoder(**model_config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006, fused=not args.cpu_check)
    teacher = copy.deepcopy(model).eval().requires_grad_(False) if args.mode == 'jepa' else None
    device_ids = None if args.cpu_check else [local_rank]
    wrap = DistributedDataParallel(model, device_ids=device_ids, find_unused_parameters=args.mode == 'dense') if world > 1 else model
    resume_file = args.out / 'latest.pt'
    if resume_file.exists() and not args.resume:
        raise FileExistsError('Existing checkpoint requires --resume')
    seen = np.zeros(len(matrix), dtype=bool)
    start = 0
    elapsed = 0.
    if args.resume:
        saved = torch.load(resume_file, map_location='cpu', weights_only=False)
        if saved['training'] != definition or saved['world'] != world or saved['data'] != data_fingerprints:
            raise ValueError('Resume config, GPU count or dataset changed')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        if teacher is not None:
            teacher.load_state_dict(saved['teacher'])
        start, seen, elapsed = saved['step'], saved['seen'], saved['elapsed']
    elif rank == 0:
        mean, scale = moments(matrix, train, meta.get('study'), meta.get('measured'))
        model.mean.copy_(torch.as_tensor(mean, device=device))
        model.scale.copy_(torch.as_tensor(scale, device=device))
        np.save(args.out / 'train_rows.npy', train)
    if world > 1:
        dist.broadcast(model.mean, src=0)
        dist.broadcast(model.scale, src=0)
    if teacher is not None and not args.resume:
        teacher.load_state_dict(model.state_dict())
    sampler = Sampler(train, meta, args.batch, args.seed)
    started = time.monotonic()
    metrics_file = args.out / 'metrics.jsonl'

    def log(row):
        encoded = json.dumps(row, allow_nan=False)
        print(encoded, flush=True)
        with metrics_file.open('a', encoding='utf-8') as handle:
            handle.write(encoded + '\n')

    if rank == 0 and start == 0:
        info = {'world': world, 'GPU': None if args.cpu_check else torch.cuda.get_device_name(device), 'torch': torch.__version__,
                'parameters': sum(param.numel() for param in model.parameters()), 'train_cells': len(train),
                'train_donors': len(np.unique(meta['donor'][train])), 'train_samples': len(np.unique(meta['sample'][train])),
                'study_cell_counts': np.bincount(meta['study'][train]).tolist() if measured is not None else [len(train)],
                'training': definition, 'data': data_fingerprints, 'step': 0}
        log(info | evaluate(model, matrix, validation, args.batch, device))
    for step in range(start, args.steps):
        model.train()
        ids = train if args.smoke else sampler.at(step)
        rows = np.array_split(ids, world)[rank]
        if rank == 0:
            seen[ids] = True
        torch.manual_seed(args.seed + 100003 * (step + 1) + rank)
        x = tensor(matrix, rows, device)
        visible = torch.rand(x.shape, device=device) >= 0.4
        if args.smoke:
            visible = torch.rand(x.shape, generator=torch.Generator(device=device).manual_seed(248), device=device) >= 0.4
        available = measured[torch.as_tensor(meta['study'][rows], device=device, dtype=torch.long)] if measured is not None else None
        if available is not None:
            visible &= available
        opt.param_groups[0]['lr'] = 0.0006 * min((step + 1) / 100, 1) * (0.15 + 0.85 * (1 + math.cos(math.pi * step / args.schedule_steps)) / 2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=not args.cpu_check):
            prediction, state, divergence = wrap(x, None if args.mode == 'dense' else visible)
            target = model.standardized(x)
            error = (prediction - target).square()
            if args.mode == 'dense':
                loss = error.mean()
            else:
                loss = reconstruction_loss(error, visible, available, world) + 0.005 * divergence
            if teacher is not None:
                target_mask = ~visible if available is None else available & ~visible
                context = model.encode(isolated_view(x, visible), visible).float()
                with torch.no_grad():
                    target_state = teacher.encode(isolated_view(x, target_mask), target_mask).float()
                prediction_state = model.predictor(context).float()
                loss = loss + 0.25 * (1 - torch.nn.functional.cosine_similarity(prediction_state, target_state).mean())
                loss = loss + 0.02 * dispersion_loss(context, world)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        if teacher is not None:
            with torch.no_grad():
                torch._foreach_lerp_(list(teacher.parameters()), list(model.parameters()), 0.01)
        current = step + 1
        record = current in {1, 100, 1000, 5000, 20000, args.steps} or current % args.steps_per_eval == 0
        if record and world > 1:
            loss = loss.detach()
            dist.all_reduce(loss)
            loss /= world
        if rank == 0 and record:
            spent = elapsed + time.monotonic() - started
            row = {'step': current, 'seconds': spent, 'cell_presentations': current * args.batch,
                   'unique_train_cells': int(seen.sum()), 'cell_presentations_per_s': current * args.batch / spent,
                   'peak_cuda_gib': 0 if args.cpu_check else torch.cuda.max_memory_allocated(device) / 2**30,
                   'train_objective_batch': loss.item(),
                   'grad_norm': norm.item(), 'learning_rate': opt.param_groups[0]['lr']}
            row |= evaluate(model, matrix, validation, args.batch, device)
            save = {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'config': model_config,
                    'training': definition, 'data': data_fingerprints, 'world': world, 'step': current,
                    'elapsed': spent, 'seen': seen, 'teacher': teacher.state_dict() if teacher is not None else None}
            temporary = args.out / 'latest.tmp'
            torch.save(save, temporary)
            temporary.replace(resume_file)
            if current in {100, 1000, 5000, 20000}:
                snapshot = args.out / f'step-{current}.pt'
                if not snapshot.exists():
                    os.link(resume_file, snapshot)
            log(row)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
