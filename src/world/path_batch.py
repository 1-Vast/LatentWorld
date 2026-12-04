"""Batch open trajectories with the same length and first-step semantics."""
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .blocks import masked_mean
from .model import decoded_rna_mean
from .objectives import require_endpoint_program_support


def advance(model, state, batch, kind):
    cond, meta = batch['condition'], batch['source']
    return model.world.step(state, model.action(cond), model.reference(cond),
                            elapsed_hours=meta.get('elapsed_hours'), event=meta['event'], source_kind=kind)


def supports_batching(model, archive, config):
    full = config.cap is None or all(config.cap >= archive.data[k].shape[1] for k in ('source_x', 'target_x'))
    modules = (model.world.encoder, model.world.population)
    return (full and config.precision == 'fp32' and not model.training
            and all(not p.requires_grad for module in modules for p in module.parameters()))


@torch.no_grad()
def _labels(world, target):
    return dict(target_z=masked_mean(world.normalize(world.encode(target)), target['valid']),
                target_y=masked_mean(target['x'], target['valid']), observed=target['observed'].any(1))


class _FrozenRows:
    def __init__(self, rows):
        self.position = {int(row): i for i, row in enumerate(rows)}
        self.states = {}
        self.labels = {}

    def gather(self, fields, rows, device):
        indices = [self.position[int(row)] for row in rows]
        return {name: torch.as_tensor(array[indices], device=device) for name, array in fields.items()}

    @torch.no_grad()
    def write(self, folder, rows, model, archive, stats, config, device):
        for start in range(0, len(rows), config.batch):
            chunk = rows[start:start + config.batch]
            batch = archive.batch(chunk, stats, device, config.cap)
            src, target = batch['source'], batch['target']
            require_endpoint_program_support(model.world, src, target)
            values = ((self.states, model.world.initial_state(src)), (self.labels, _labels(model.world, target)))
            for fields, tensors in values:
                for name, tensor in tensors.items():
                    data = tensor.cpu().numpy()
                    if name not in fields:
                        fields[name] = np.lib.format.open_memmap(
                            Path(folder) / (name + '.npy'), mode='w+', dtype=data.dtype,
                            shape=(len(rows), *data.shape[1:]))
                    fields[name][start:start + len(chunk)] = data


@contextmanager
def frozen_rows(model, archive, stats, config, device):
    """Cache training/validation observations for one fit, closing files before unlink on all exits."""
    rows = np.flatnonzero(np.isin(archive.splits, ('train', 'val')))
    cache = _FrozenRows(rows)
    with TemporaryDirectory() as folder:
        try:
            cache.write(folder, rows, model, archive, stats, config, device)
            yield cache
        finally:
            for fields in (cache.states, cache.labels):
                for array in fields.values():
                    array._mmap.close()
                fields.clear()


def _batch_loss(model, archive, paths, stats, config, device, rng, cache=None):
    """Return one time-averaged loss per path. Only its first source initializes the state."""
    total = 0.
    for step, rows in enumerate(np.stack(paths, axis=1)):
        if cache is None:
            batch = archive.batch(rows, stats, device, config.cap, rng)
            src, target = batch['source'], batch['target']
            require_endpoint_program_support(model.world, src, target)
            if step == 0:
                state = model.world.initial_state(src)
            labels = _labels(model.world, target)
        else:
            batch = archive.schedule_batch(rows, device)
            if step == 0:
                state = cache.gather(cache.states, rows, device)
            labels = cache.gather(cache.labels, rows, device)
        kind = archive.source_kind if archive.data['step_index'][rows[0]] == 0 else 'pretreatment'
        state = advance(model, state, batch, kind)
        pred = decoded_rna_mean(model.world, state)
        observed = labels['observed']
        error = (pred - labels['target_y']).masked_fill(~observed, 0.)
        rna = error.square().sum(-1) / observed.sum(-1)
        total = total + (model.world.state_mean(state) - labels['target_z']).square().mean(-1) + rna
    return total / len(paths[0])


def _path_loss(model, archive, ix, stats, config, device, rng):
    return _batch_loss(model, archive, [ix], stats, config, device, rng).squeeze(0)


def path_objective(model, archive, paths, stats, config, device, rng, mode, cache):
    if mode == 'serial':
        return torch.stack([_path_loss(model, archive, path, stats, config, device, rng) for path in paths]).mean()
    buckets = defaultdict(list)
    for path in paths:
        kind = archive.source_kind if archive.data['step_index'][path[0]] == 0 else 'pretreatment'
        buckets[len(path), kind].append(path)
    losses = []
    for bucket in buckets.values():
        for offset in range(0, len(bucket), config.batch):
            losses.append(_batch_loss(model, archive, bucket[offset:offset + config.batch],
                                      stats, config, device, rng, cache))
    return torch.cat(losses).mean()
