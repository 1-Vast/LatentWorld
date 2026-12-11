"""Compare conditional flows with identical architecture and different information."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[2] / 'population-dynamics' / '2026-12-06-shared-population-flow' / 'flow'))
import run as base


VARIANTS = {
    'cloud': ('cloud', 'noise', False),
    'covariance': ('covariance', 'noise', False),
    'diagonal': ('diagonal', 'noise', False),
    'state_start': ('cloud', 'state', False),
    'direct': ('cloud', 'noise', True),
}
SEEDS = (609, 812, 1403)


def moments(cloud):
    mu = cloud.mean(-2, keepdim=True)
    centered = cloud - mu
    cov = centered.mT @ centered / cloud.shape[-2]
    return mu, cov


def whiten(cloud):
    mu, cov = moments(cloud.double())
    values, vectors = torch.linalg.eigh(cov)
    if torch.any(values < 1e-10):
        raise ValueError('Covariance coloring requires a full rank source template')
    inverse = (vectors * values.rsqrt().unsqueeze(-2)) @ vectors.mT
    return (cloud - mu) @ inverse


def paint(white, cloud, mode='covariance'):
    mu, cov = moments(cloud.double())
    if mode == 'diagonal':
        cov = torch.diag_embed(cov.diagonal(dim1=-2, dim2=-1))
    values, vectors = torch.linalg.eigh(cov)
    root = (vectors * values.clamp_min(0).sqrt().unsqueeze(-2)) @ vectors.mT
    return (white @ root + mu).to(cloud.dtype)


class Field(base.Field):
    def __init__(self, mode, white):
        super().__init__()
        self.mode = mode
        self.white = white

    def context(self, cloud, schedule):
        if self.mode != 'cloud':
            # Only data values are needed here. The rollout gradient through the
            # statistics is handled by the differentiable Cholesky version below.
            mu, cov = moments(cloud.double())
            if self.mode == 'diagonal':
                scale = torch.diag_embed(cov.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).sqrt())
            else:
                scale = torch.linalg.cholesky(cov + 1e-10 * torch.eye(base.D, dtype=cov.dtype))
            cloud = (self.white @ scale.mT + mu).to(cloud.dtype)
        return super().context(cloud, schedule)


def directions(seed, size):
    v = base.tensor(np.random.default_rng(seed).normal(size=(base.D, size)))
    return v / v.norm(dim=0)


def fit(x, t, group, variant, seed, noise, white, dirs, updates):
    mode, origin, direct = variant
    torch.manual_seed(seed)
    model = Field(mode, white)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    a, b, combined = base.schedules(t)
    source = x[:, 0] if direct else torch.cat([x[:, 0], x[:, 1]])
    target = x[:, 2] if direct else torch.cat([x[:, 1], x[:, 2]])
    schedule = combined if direct else torch.cat([a, b])
    start = noise.expand_as(source) if origin == 'noise' else source
    matched = base.pair(start, target)
    rng = np.random.default_rng(seed)
    def draw(groups):
        _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
        weight = 1 / counts[inverse]
        return rng.choice(len(groups), 16, p=weight / weight.sum())
    groups = group if direct else np.tile(group, 2)
    for _ in range(updates):
        i = draw(groups)
        u = torch.rand((len(i), 1, 1))
        left, right = start[i], matched[i]
        field = model(torch.lerp(left, right, u), u, model.context(source[i], schedule[i]))
        prediction = base.advance(model, source[i], schedule[i], origin, 0, 4, noise)
        loss = (field - (right - left)).square().mean()
        loss = loss + base.sliced(prediction, target[i], dirs).mean()
        if not direct:
            j = draw(group)
            mid = base.advance(model, x[j, 0], a[j], origin, 0, 4, noise)
            end = base.advance(model, mid, b[j], origin, 0, 4, noise)
            loss = loss + base.sliced(end, x[j, 2], dirs).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


@torch.no_grad()
def predict(model, x, t, donors, variant, noise, white):
    mode, origin, direct = variant
    a, b, combined = base.schedules(t)
    def advance(cloud, schedule):
        return base.advance(model, cloud, schedule, origin, 0, 4, noise)
    if direct:
        return {'end': advance(x[:, 0], combined)}, {}
    mid = advance(x[:, 0], a)
    forecasts = {'end': advance(mid, b), 'mid': mid, 'restart': advance(x[:, 1], b)}
    if mode != 'cloud' or origin != 'noise':
        return forecasts, {}
    gaussian = paint(white, mid)
    own_mean, own_cov = moments(mid.double())
    gauss_mean, gauss_cov = moments(gaussian.double())
    diagnostics = {'gaussian_mean_max': float((own_mean-gauss_mean).abs().max()),
                   'gaussian_cov_max': float((own_cov-gauss_cov).abs().max())}
    forecasts['gaussian_mid'] = advance(gaussian, b)
    swap = mid.clone()
    valid = np.zeros(len(t), dtype=bool)
    for clock in t.unique(dim=0):
        ids = torch.where((t == clock).all(1))[0]
        if len(ids) > 1:
            # Different trajectories in a matched schedule. Each uses a distinct donor
            # for this first-window corpus, checked once in main.
            assert len(set(donors[ids.numpy()])) == len(ids)
            swap[ids] = paint(whiten(mid[ids.roll(1)]), mid[ids])
            valid[ids.numpy()] = True
    if valid.any():
        mu, cov = moments(swap.double())
        diagnostics.update(shape_mean_max=float((mu-own_mean).abs().max()),
                           shape_cov_max=float((cov-own_cov).abs().max()))
    forecasts['swapped_shape'] = advance(swap, b)
    forecasts['swap_valid'] = torch.from_numpy(valid)
    return forecasts, diagnostics


def evaluate(prediction, truth, groups, dirs, subset=None):
    if subset is None:
        subset = np.ones(len(truth), dtype=bool)
    rmse = base.sliced(prediction, truth, dirs).sqrt().numpy()
    grouped = {str(g): float(rmse[subset & (groups == g)].mean()) for g in np.unique(groups[subset])}
    return {'macro': float(np.mean(list(grouped.values()))) if grouped else None,
            'groups': grouped, 'n': int(subset.sum())}


def synthetic():
    a = np.repeat([-1., 1.], 16)
    b = np.repeat([-2., 0., 2.], [4, 24, 4])
    x = np.stack([a, b])
    targets = (.2 * (x**4).mean(1))
    low_order_rmse = np.sqrt(np.square(targets - targets.mean()).mean())
    # Positive and negative controls have exactly the same initial statistics.
    np.testing.assert_allclose(x.mean(1), [0, 0])
    np.testing.assert_allclose(x.var(1), [1, 1])
    np.testing.assert_allclose(low_order_rmse, .3)
    return {'mean': x.mean(1).tolist(), 'variance': x.var(1).tolist(),
            'positive_targets': targets.tolist(), 'positive_low_order_oracle_rmse': float(low_order_rmse),
            'positive_fourth_moment_oracle_rmse': 0., 'negative_low_order_oracle_rmse': 0.}


def main(data_path, output, updates):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    base.DEVICE = torch.device('cpu')
    noise = base.tensor(np.random.default_rng(602).normal(size=(1, base.N, base.D)))
    white = whiten(base.tensor(np.random.default_rng(772).normal(size=(1, base.N, base.D))))
    dirs, test_dirs = directions(603, 32), directions(604, 64)
    keys = ('source_x','target_x','source_observed','target_observed','source_valid','target_valid',
            'split','source_id','target_id','group_id','trajectory_id','step_index',
            'source_time_hours','elapsed_hours','background_id','source_canonical_donor_id')
    with np.load(data_path) as archive:
        data = {key: archive[key] for key in keys}
    with data_path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = {'data_sha256': digest, 'updates': updates, 'synthetic': synthetic(), 'cohorts': {}}
    for cohort in ('Cuomo', 'Jerber'):
        folder = output / cohort
        folder.mkdir(parents=True, exist_ok=True)
        x, t, names, split, groups = base.projection(cohort, data, folder)
        donors = np.array([data['source_canonical_donor_id'][np.flatnonzero(data['trajectory_id'] == name)[0]] for name in names])
        for field in (donors, groups):
            for key in np.unique(field):
                assert len(set(split[field == key])) == 1
        tr, te = split == 'train', split == 'test'
        np.savez_compressed(folder/'truth.npz', clouds=x[te].numpy(), groups=groups[te],
                            names=names[te], donors=donors[te], schedule=t[te].numpy(), dirs=test_dirs.numpy())
        result['cohorts'][cohort] = rows = {}
        for seed in SEEDS:
            rows[str(seed)] = {}
            for name, variant in VARIANTS.items():
                model = fit(x[tr], t[tr], groups[tr], variant, seed, noise, white, dirs, updates)
                predictions, diagnostics = predict(model, x[te], t[te], donors[te], variant, noise, white)
                valid = predictions.pop('swap_valid', torch.zeros(int(te.sum()), dtype=torch.bool)).numpy()
                scores = {k: evaluate(v, x[te, 1 if k=='mid' else 2], groups[te], test_dirs,
                                      valid if k=='swapped_shape' else None) for k,v in predictions.items()}
                if 'swapped_shape' in scores:
                    scores['end_swap_subset'] = evaluate(predictions['end'], x[te, 2], groups[te], test_dirs, valid)
                rows[str(seed)][name] = {'scores': scores, 'moment_check': diagnostics}
                np.savez_compressed(folder/f'{seed}-{name}.npz', swap_valid=valid,
                                    **{k:v.numpy() for k,v in predictions.items()})
                torch.save(model.state_dict(),folder/f'{seed}-{name}.pt')
                print(cohort, seed, name, scores['end']['macro'], flush=True)
        (output/'results.json').write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--updates', type=int, default=160)
    args = parser.parse_args()
    main(args.data, args.output, args.updates)
