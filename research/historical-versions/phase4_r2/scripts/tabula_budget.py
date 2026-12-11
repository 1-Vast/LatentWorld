from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from src.world.config import WorldConfig
from src.world.model import LatentWorld
from src.world.objectives import representation_loss
from tabula_static_smoke import AutoEncoder


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    with np.load(args.data, allow_pickle=False) as data:
        x = torch.from_numpy(data['x']).to(args.device, torch.float32)
        roles, donors, samples = (data[key].astype(str) for key in ('role', 'donor', 'sample'))
    split = {key: torch.as_tensor(np.flatnonzero(roles == key), device=x.device)
             for key in ('train', 'val', 'test')}
    for labels in (donors, samples):
        assert all(len(set(roles[labels == name])) == 1 for name in set(labels))
    if not torch.isfinite(x).all():
        raise ValueError('Nonfinite input')
    n_genes = x.shape[1]
    config = WorldConfig.small(n_genes, anchor_programs=args.arm in ('random_anchor', 'biological_anchor'))
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.arm == 'ae':
        model = AutoEncoder(n_genes, config.latent, config.width)
    else:
        programs = None
        if config.anchor_programs:
            groups = torch.arange(n_genes) * config.groups // n_genes
            rng = torch.Generator().manual_seed(args.seed + 1000)
            permutation = torch.randperm(n_genes, generator=rng)
            if args.program_matrix:
                programs = torch.from_numpy(np.load(args.program_matrix, allow_pickle=False))
                if args.arm == 'random_anchor':
                    programs = programs[permutation]
            else:
                programs = one_hot(groups[permutation], config.groups).float()
        model = LatentWorld(config, program_matrix=programs)
    model.to(args.device)
    if args.arm == 'ae':
        encode, decode = model.encoder, model.decoder
    else:
        encode = lambda values: model.encoder(values[None], torch.ones_like(values[None], dtype=torch.bool))[0][0]
        decode = model.decoder
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    rng = torch.Generator(device=x.device).manual_seed(args.seed + 2000)
    if x.is_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    @torch.no_grad()
    def score(indices):
        model.eval()
        latent = torch.cat([encode(x[rows]) for rows in indices.split(args.batch)])
        pred = torch.cat([decode(chunk) for chunk in latent.split(args.batch)])
        error = pred - x[indices]
        return float(error.square().mean().sqrt()), latent, error

    curve = []
    best = float('inf')
    best_step = None
    train = split['train']
    before_training = perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        rows = torch.randint(len(train), (args.batch,), device=x.device, generator=rng)
        values = x[train[rows]]
        optimizer.zero_grad(set_to_none=True)
        terms = {}
        if args.arm == 'ae':
            loss = (model(values) - values).square().mean()
        else:
            source = {'x': values[None], 'observed': torch.ones_like(values[None], dtype=torch.bool),
                      'valid': torch.ones_like(values[None, :, 0], dtype=torch.bool)}
            loss, terms = representation_loss(model, source, mask_rate=0.15, spatial_mode='off', structure_weight=0)
        loss.backward()
        optimizer.step()
        if args.arm != 'ae':
            model.ema()
        if step == 1 or step % 200 == 0 or step == args.steps:
            val, _, _ = score(split['val'])
            if not np.isfinite(val):
                raise ValueError(f'Nonfinite validation error at {step}')
            row = {'step': step, 'batch_loss': float(loss.detach()), 'val_rmse': val,
                   'loss_terms': {key: float(value.detach()) for key, value in terms.items()}}
            curve.append(row)
            print(json.dumps(row), flush=True)
            if val < best:
                best, best_step = val, step
                torch.save(model.state_dict(), out / 'best.pt')
    model.load_state_dict(torch.load(out / 'best.pt', map_location=x.device, weights_only=True))
    test, latent, error = score(split['test'])
    values = torch.linalg.eigvalsh(torch.cov(latent.T)).clamp_min(0)
    prob = values / values.sum().clamp_min(1e-12)
    effective_rank = float((-torch.special.xlogy(prob, prob).sum()).exp()) if values.sum() > 0 else 0.0
    test_donors = donors[roles == 'test']
    receipt = {'experiment': out.name, 'arm': args.arm, 'seed': args.seed,
               'data': str(args.data), 'data_sha256': sha256(args.data.read_bytes()).hexdigest(),
               'script_sha256': sha256(Path(__file__).read_bytes()).hexdigest(), 'shape': list(x.shape),
               'torch': str(torch.__version__), 'numpy': np.__version__, 'device': args.device,
               'dtype': str(x.dtype), 'model_config': config.to_dict() if args.arm != 'ae' else {'latent': config.latent, 'width': config.width},
               'steps': args.steps, 'batch': args.batch, 'lr': args.lr,
               'program_matrix_sha256': sha256(args.program_matrix.read_bytes()).hexdigest() if args.program_matrix else None,
               'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
               'parameters_with_grad_at_last_step': sum(p.numel() for p in model.parameters() if p.grad is not None),
               'best_step': best_step, 'val_rmse': best, 'test_rmse': test, 'curve': curve,
               'test_donor_rmse': {donor: float(error[test_donors == donor].square().mean().sqrt())
                                   for donor in sorted(set(test_donors))},
               'latent_variances': latent.var(dim=0).tolist(), 'effective_rank': effective_rank,
               'input_seconds': before_training - started, 'seconds': perf_counter() - started,
               'peak_gpu_bytes': torch.cuda.max_memory_allocated() if x.is_cuda else None}
    (out / 'receipt.json').write_text(json.dumps(receipt, allow_nan=False, indent=2) + '\n')


if __name__ == '__main__':
    parser = ArgumentParser(description='Matched-budget static Tabula representation diagnostic')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=('ae', 'jepa', 'random_anchor', 'biological_anchor'), required=True)
    parser.add_argument('--program-matrix', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.arm == 'biological_anchor' and args.program_matrix is None:
        parser.error('--biological-anchor requires --program-matrix')
    run(args)

