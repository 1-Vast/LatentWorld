from dataclasses import replace
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from test_trajectory_evaluation import archive_data
from src.world.action import ActionConfig, ConditionedExperiment
from src.world import LatentWorld, WorldConfig
from src.world import trajectory as path_batch
from src.world.blocks import masked_mean
from src.world.data import Archive, GeneStats
from src.world.training import TrainConfig
from src.world.trajectory import advance
from src.world.trajectory import paths


@pytest.fixture
def experiment(tmp_path):
    pack = archive_data()
    odd = np.char.endswith(pack['group_id'], '1')
    for side in ('source', 'target'):
        pack[side + '_observed'][:, -1] = False
        pack[side + '_observed'][odd, 4] = False
        pack[side + '_valid'][::3, 2:] = False
    pack['source_kind'] = np.array('contemporaneous_control')
    pack['source_time_hours'] = np.where(odd, np.nan, 12 * pack['step_index']).astype('f')
    np.savez(tmp_path / 'edges.npz', **pack)
    archive = Archive(tmp_path / 'edges.npz', 'endpoint')
    torch.manual_seed(144)
    world = LatentWorld(WorldConfig.small(8, width=16, heads=2, groups=4, latent=8, action_dim=4))
    model = ConditionedExperiment(world, ActionConfig({'structure': 1}, dim=4), archive.source_kind)
    model.eval().requires_grad_(False)
    model.world.transition.requires_grad_(True)
    model.action_encoder.requires_grad_(True)
    return model, archive, GeneStats.fit(archive), TrainConfig(batch=2, cap=10)


def test_path_losses_preserve_per_path_and_measured_gene_weights(experiment):
    model, archive, stats, cfg = experiment
    chains = paths(archive, 'train')
    chains = [chains[0], chains[1][1:], chains[2], chains[3][1:], chains[0][:1]]
    with torch.no_grad():
        model.world.decoder.output[-1].bias[-1] = 1e22
    # Independently form the original scalar loss, retaining only observed genes.
    expected = []
    for path in chains:
        losses = []
        for step, row in enumerate(path):
            batch = archive.batch([row], stats, 'cpu', cfg.cap)
            src, target = batch['source'], batch['target']
            if step == 0:
                state = model.world.initial_state(src)
            kind = archive.source_kind if archive.data['step_index'][row] == 0 else 'pretreatment'
            state = advance(model, state, batch, kind)
            pred = masked_mean(model.world.decode(state['z']), state['valid'])
            y = masked_mean(target['x'], target['valid'])
            with torch.no_grad():
                z = masked_mean(model.world.normalize(model.world.encode(target)), target['valid'])
            obs = target['observed'].any(1)
            losses.append((pred[obs] - y[obs]).square().mean() + (model.world.state_mean(state) - z).square().mean())
        expected.append(torch.stack(losses).mean())
    ref = torch.stack(expected).mean()
    ref.backward()
    gradients = {n: p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}

    with path_batch.frozen_rows(model, archive, stats, cfg, 'cpu') as cache:
        assert set(cache.position) == set(np.flatnonzero(archive.splits != 'test'))
        for mode in ('serial', 'group', 'cache'):
            model.zero_grad(set_to_none=True)
            loss = path_batch.path_objective(model, archive, chains, stats, cfg, 'cpu',
                                             np.random.default_rng(3), mode, cache if mode == 'cache' else None)
            torch.testing.assert_close(loss, ref)
            loss.backward()
            for name, param in model.named_parameters():
                if name in gradients:
                    torch.testing.assert_close(param.grad, gradients[name], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize('during_fill', [True, False])
def test_partial_or_interrupted_cache_is_removed(experiment, tmp_path, monkeypatch, during_fill):
    model, archive, stats, cfg = experiment
    folder = tmp_path / 'cache'
    monkeypatch.setattr(path_batch, 'TemporaryDirectory', lambda: TemporaryDirectory(dir=folder))
    folder.mkdir()
    sentinel = ValueError('cancel after maps are open')
    original = path_batch._labels
    def fail_later(*args):
        if list(folder.glob('*/*.npy')):
            raise sentinel
        return original(*args)
    if during_fill:
        monkeypatch.setattr(path_batch, '_labels', fail_later)
    with pytest.raises(ValueError) as raised:
        with path_batch.frozen_rows(model, archive, stats, cfg, 'cpu'):
            assert list(folder.glob('*/*.npy'))
            raise sentinel
    assert raised.value is sentinel
    assert list(folder.iterdir()) == []


def test_random_or_trainable_observations_use_serial(experiment):
    model, archive, _, cfg = experiment
    assert path_batch.supports_batching(model, archive, cfg)
    assert not path_batch.supports_batching(model, archive, replace(cfg, cap=2))
    assert not path_batch.supports_batching(model, archive, replace(cfg, precision='bf16'))
    assert not path_batch.supports_batching(model.train(), archive, cfg)
    model.eval().world.encoder.requires_grad_(True)
    assert not path_batch.supports_batching(model, archive, cfg)
