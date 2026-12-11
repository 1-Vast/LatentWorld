"""Replay frozen RNA flows and test fixed training changes for restart."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[2] / 'v5' / 'conditional-population-flow'))
import study as prior

base = prior.base


def transition(model, cloud, clock, noise):
    return base.advance(model, cloud, clock, 'noise', 0, 4, noise)


def fit(x, t, groups, seed, white, noise, dirs, mode):
    torch.manual_seed(seed)
    model = prior.Field('covariance', white)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    a, b, _ = base.schedules(t)
    source, target, clock, edge_group = x[:, 1], x[:, 2], b, groups
    if mode == 'mixed':
        source = torch.cat([x[:, 0], source])
        target = torch.cat([x[:, 1], target])
        clock = torch.cat([a, clock])
        edge_group = np.tile(groups, 2)
    start = noise.expand_as(source)
    paired = base.pair(start, target)
    rng = np.random.default_rng(seed)

    def draw(labels):
        _, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
        w = 1 / counts[inv]
        return rng.choice(len(labels), 16, p=w/w.sum())

    for step in range(160):
        i = draw(edge_group)
        u = torch.rand((len(i), 1, 1))
        left, right = start[i], paired[i]
        velocity = model(torch.lerp(left, right, u), u, model.context(source[i], clock[i]))
        prediction = transition(model, source[i], clock[i], noise)
        loss = (velocity-(right-left)).square().mean() + base.sliced(prediction, target[i], dirs).mean()
        if mode == 'mixed':
            j = draw(groups)
            mid = x[j, 1] if step % 2 else transition(model, x[j, 0], a[j], noise)
            end = transition(model, mid, b[j], noise)
            loss = loss + base.sliced(end, x[j, 2], dirs).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def four_inputs(predicted, measured, white):
    # The re-encoding uses only the input moments, so fixed reference particle
    # shape has no effect apart from floating point arithmetic.
    p_mean, p_cov = prior.moments(predicted.double())
    m_mean, m_cov = prior.moments(measured.double())
    choices = {'pp': (p_mean, p_cov), 'mp': (m_mean, p_cov),
               'pm': (p_mean, m_cov), 'mm': (m_mean, m_cov)}
    for key, (mean, cov) in choices.items():
        values, vectors = torch.linalg.eigh(cov)
        root = (vectors * values.clamp_min(0).sqrt().unsqueeze(-2)) @ vectors.mT
        cloud = (white @ root + mean).float()
        check_mean, check_cov = prior.moments(cloud.double())
        torch.testing.assert_close(check_mean, mean, atol=5e-7, rtol=0)
        torch.testing.assert_close(check_cov, cov, atol=5e-7, rtol=0)
        yield key, cloud


def load_data(path):
    keys = ('source_x','target_x','source_observed','target_observed','source_valid','target_valid',
            'split','source_id','target_id','group_id','trajectory_id','step_index',
            'source_time_hours','elapsed_hours','background_id')
    with np.load(path) as archive:
        return {key: archive[key] for key in keys}


def main(data, archive, out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    base.DEVICE = torch.device('cpu')
    digest = hashlib.file_digest(data.open('rb'), 'sha256').hexdigest()
    assert digest == '047cf2912515bc49f8e76ea194be01e33e16970ac4f50b82b4384fb231531443'
    dataset = load_data(data)
    noise = base.tensor(np.random.default_rng(602).normal(size=(1, base.N, base.D)))
    white = prior.whiten(base.tensor(np.random.default_rng(772).normal(size=(1, base.N, base.D))))
    dirs, test_dirs = prior.directions(603, 32), prior.directions(604, 64)
    for cohort in ('Cuomo', 'Jerber'):
        folder = out/cohort
        folder.mkdir(parents=True, exist_ok=True)
        x, t, names, split, groups = base.projection(cohort, dataset, folder)
        tr, te = split == 'train', split == 'test'
        assert not set(groups[tr]) & set(groups[te])
        with np.load(archive/cohort/'truth.npz') as old:
            np.testing.assert_array_equal(names[te], old['names'])
            np.testing.assert_allclose(x[te], old['clouds'], atol=1e-6, rtol=0)
        test = x[te]
        a, b, _ = base.schedules(t[te])
        np.savez_compressed(folder/'truth.npz', target=test[:,2], groups=groups[te], dirs=test_dirs, names=names[te])
        for seed in prior.SEEDS:
            model = prior.Field('covariance', white)
            model.load_state_dict(torch.load(archive/cohort/f'{seed}-covariance.pt', weights_only=True))
            with torch.no_grad():
                mid = transition(model, test[:,0], a, noise)
                frozen = {key: transition(model, cloud, b, noise) for key, cloud in four_inputs(mid, test[:,1], white)}
                with np.load(archive/cohort/f'{seed}-covariance.npz') as old:
                    torch.testing.assert_close(mid, torch.from_numpy(old['mid']), atol=1e-6, rtol=0)
                    for key, old_key in [('pp','end'), ('mm','restart')]:
                        torch.testing.assert_close(frozen[key], torch.from_numpy(old[old_key]), atol=1e-6, rtol=0)
            values = dict(frozen)
            for mode in ('mixed','observed'):
                model = fit(x[tr], t[tr], groups[tr], seed, white, noise, dirs, mode)
                torch.save(model.state_dict(), folder/f'{seed}-{mode}.pt')
                with torch.no_grad():
                    values[f'{mode}_restart'] = transition(model, test[:,1], b, noise)
                    if mode == 'mixed':
                        values['mixed_open'] = transition(model, transition(model, test[:,0], a, noise), b, noise)
            np.savez_compressed(folder/f'{seed}.npz', **{k:v.numpy() for k,v in values.items()})
            print(cohort, seed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('data','archive','out'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    main(args.data, args.archive, args.out)
