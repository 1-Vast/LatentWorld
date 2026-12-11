"""Research backends for the v4 path objective. Observations enter only the loss or the origin."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.world.blocks import masked_mean
from src.world.objectives import require_endpoint_program_support
from src.world.trajectory import _path_loss, advance


def supports(model, archive, config):
    frozen = all(not p.requires_grad for module in (model.world.encoder, model.world.population)
                 for p in module.parameters())
    full = config.cap is None or all(config.cap >= archive.data[k].shape[1]
                                     for k in ('source_x', 'target_x'))
    return frozen and not model.training and full and config.precision == 'fp32'


@torch.no_grad()
def labels(world, target):
    return (masked_mean(world.normalize(world.encode(target)), target['valid']),
            masked_mean(target['x'], target['valid']), target['observed'].any(1))


class FrozenRows:
    """Ephemeral mmap for a single immutable observation encoder and one archive."""
    def __init__(self, folder, model, archive, stats, config, device, rows):
        if not supports(model, archive, config):
            raise ValueError('cache requires fixed observation encoding without cell subsampling')
        rows = np.unique(rows)
        if np.any(archive.splits[rows] == 'test'):
            raise ValueError('fit cache supports training and validation rows only')
        self.position = dict(zip(map(int, rows), range(len(rows))))
        self.arrays = {}
        for start in range(0, len(rows), config.batch):
            chunk = rows[start:start+config.batch]
            batch = archive.batch(chunk, stats, device, config.cap)
            src, target = batch['source'], batch['target']
            require_endpoint_program_support(model.world, src, target)
            with torch.no_grad():
                values = model.world.initial_state(src)
                values.update(zip(('target_z','target_y','observed'), labels(model.world,target)))
            for name, value in values.items():
                array = value.detach().cpu().numpy()
                if name not in self.arrays:
                    self.arrays[name] = np.lib.format.open_memmap(Path(folder)/(name+'.npy'), mode='w+',
                        dtype=array.dtype, shape=(len(rows),*array.shape[1:]))
                self.arrays[name][start:start+len(chunk)] = array
        for array in self.arrays.values():
            array.flush()

    def gather(self, rows, device, target=False):
        indices = [self.position[int(r)] for r in rows]
        target_names = ('target_z','target_y','observed')
        if target:
            return tuple(torch.as_tensor(self.arrays[k][indices],device=device) for k in target_names)
        return {k:torch.as_tensor(v[indices],device=device) for k,v in self.arrays.items()
                if k not in target_names}


def path_objective(model, archive, chains, stats, config, device, rng, mode='serial', cache=None):
    if mode == 'serial' or not supports(model, archive, config):
        return torch.stack([_path_loss(model,archive,s,stats,config,device,rng) for s in chains]).mean()
    if mode not in ('group','fuse','cache') or (mode=='cache' and cache is None):
        raise ValueError('unknown batching mode or missing cache')
    buckets = defaultdict(list)
    for ix in chains:
        # Following real paths are contiguous, later steps have pretreatment semantics.
        kind = archive.source_kind if archive.data['step_index'][ix[0]]==0 else 'pretreatment'
        buckets[len(ix),kind].append(ix)
    losses = []
    for (horizon,kind), paths in buckets.items():
        for offset in range(0,len(paths),config.batch):
            rowgrid = np.stack(paths[offset:offset+config.batch],axis=1)
            size = rowgrid.shape[1]
            if mode == 'cache':
                state = cache.gather(rowgrid[0],device)
                targets = [cache.gather(rows,device,True) for rows in rowgrid]
                schedules = [archive.schedule_batch(rows,device) for rows in rowgrid]
            else:
                schedules = [archive.batch(rows,stats,device,config.cap,rng) for rows in rowgrid]
                for b in schedules:
                    require_endpoint_program_support(model.world,b['source'],b['target'])
                state = model.world.initial_state(schedules[0]['source'])
                if mode == 'fuse':
                    joined = {k:torch.cat([b['target'][k] for b in schedules]) for k in ('x','valid','observed')}
                    targets = list(zip(*(v.split(size) for v in labels(model.world,joined))))
                else:
                    targets = [labels(model.world,b['target']) for b in schedules]
            total = 0.
            for step,(b,(z,y,observed)) in enumerate(zip(schedules,targets)):
                state = advance(model,state,b,kind if step==0 else 'pretreatment')
                pred = masked_mean(model.world.decode(state['z']),state['valid'])
                rna = ((pred-y).square()*observed).sum(-1)/observed.sum(-1)
                total = total + rna + (model.world.state_mean(state)-z).square().mean(-1)
            losses.append(total/horizon)
    return torch.cat(losses).mean()
