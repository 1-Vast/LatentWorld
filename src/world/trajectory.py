"""Learn and reuse the same latent transition on linked population observations."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.world.action import ConditionedExperiment
from src.runtime import setup
from .data import Archive, GeneStats
from .encoder import validate_query_schema
from .blocks import masked_mean
from .objectives import require_endpoint_program_support
from src.tasks.rna_prediction import decoded_rna_mean
from .training import (TrainConfig, _autocast, _cpu_state, _optimizer_step, _physical_registry,
                       audit_endpoint_programs, audit_parent, endpoint_partitions, file_hash, load_experiment,
                       load_world, read, save)


def paths(archive,split):
    if not archive.trajectories:
        raise ValueError('trajectory_id, step_index and event required for trajectory training and evaluation')
    return [ix for ix in archive.trajectories if archive.splits[ix[0]]==split]


def load_stepper(checkpoint,device='cpu'):
    payload=read(checkpoint,device)
    if payload['stage']=='endpoint':
        return load_experiment(checkpoint,device)
    if payload['stage']!='base_transition':
        raise ValueError('train the base or endpoint transition before rollout')
    model=ConditionedExperiment(load_world(payload,device),None,'pretreatment').eval()
    return model,payload,GeneStats(**payload['stats'])


def _partition_keys(protocols):
    keys={"group","population","sample_id","donor_id","section_id"}
    if protocols & {"cold_condition","cold_family","joint"}:
        keys.update(("condition","descriptor"))
    if protocols & {"cold_family","joint"}:
        keys.add("family")
    if protocols & {"cold_context","joint"}:
        keys.add("background")
    return keys


def check_partition_role(previous,current,role,protocols):
    for earlier,row in previous.items():
        if role!=earlier:
            for k in _partition_keys(protocols):
                if set(current[k]).intersection(row.get(k,())):
                    raise ValueError(f"calibration {k} overlaps parent {earlier} and current {role}")


def audit_calibration(parent,archive,data,partitions):
    """Carry exact split identities across stages, permitting overlap in the same role."""
    from src.tasks.rna_evaluation import _physical_sets
    roles=("train","val","test")
    previous=parent.get("endpoint_partitions")
    uncertain=dict(parent.get("legacy_unassigned_partitions",{}))
    if previous is None and parent["archive_hash"]==file_hash(data) and "trajectory_horizon" not in parent:
        previous=partitions
    protocols=set(parent.get("partition_protocols",[parent["protocol"]]))|{archive.protocol}
    keys=_partition_keys(protocols)
    if (previous is None or uncertain) and keys & {"condition","family","descriptor","background"}:
        raise ValueError("external cold-protocol calibration requires a parent checkpoint with exact endpoint partitions")
    if previous is None:
        # Old checkpoints did not retain cold identities by role. No name or
        # partial action-support sample certifies that the other folds were disjoint.
        previous={r:{k:[] for k in keys} for r in roles}
        for role in ("train","val"):
            previous[role]["group"]=parent.get(role+"_groups",[])
            previous[role]["population"]=parent.get(role+"_populations",[])
        ambiguous=_physical_sets(parent.get("physical_identity_registry",{}))
        ambiguous["population"]=set(parent.get("endpoint_used_populations",[]))-set(previous["train"]["population"])-set(previous["val"]["population"])
        uncertain={k:sorted(v) for k,v in ambiguous.items()}
    for role in roles:
        check_partition_role(previous,partitions[role],role,protocols)
        for k,old in uncertain.items():
            if set(old).intersection(partitions[role][k]):
                raise ValueError("legacy calibration checkpoint has an overlapping identity without its original split: "+k)
    # Representation sources have their own inductive audit; older pretrain
    # checkpoints combine training and model-selection physical IDs.
    static=_physical_sets(parent.get("pretrain_physical_identity_registry",{}))
    static.update(group=set(parent.get("pretrain_used_groups",[])),population=set(parent.get("pretrain_used_populations",[])))
    for role in ("val","test"):
        if any(ids.intersection(partitions[role][k]) for k,ids in static.items()):
            raise ValueError("calibration held-out population overlaps prior representation data")
    merged={role:{k:sorted(set(v)|set(previous[role].get(k,()))) for k,v in row.items()}
            for role,row in partitions.items()}
    return merged,sorted(protocols),uncertain


def fit_transition(data,parent,out,config=TrainConfig(),*,horizon=2,path_batching='group'):
    """Fit real untreated edges (1B), or calibrate a fitted drug model on real sequences (2B)."""
    if type(horizon)!=int or horizon<1:
        raise ValueError('positive integer horizon required')
    if path_batching not in ('serial','group','cache'):
        raise ValueError('path_batching must be serial, group or cache')
    a=Archive(data,'endpoint')
    train,valid=paths(a,'train'),paths(a,'val')
    if 'elapsed_hours' not in a.data:
        raise ValueError('transition fitting needs the measured elapsed_hours')
    device=setup(config.seed,config.device)
    parent_info=read(parent,device)
    if parent_info['stage']=='representation':
        audit_parent(parent_info,a)
        if np.any(a.data['event']!=0) or a.source_kind!='pretreatment':
            raise ValueError('base transition requires real untreated ordered snapshots')
        model=ConditionedExperiment(load_world(parent_info,device),None,'pretreatment')
        stats=GeneStats(**parent_info['stats'])
        stage='base_transition'
    elif parent_info['stage']=='endpoint':
        model,_,stats=load_stepper(parent,device)
        # Endpoints and observation times can change; molecular axes and action descriptors must agree.
        keys=set(a.schema())-{'endpoint_label','source_kind'}
        validate_query_schema({k:a.schema()[k] for k in keys},{k:parent_info['schema'][k] for k in keys})
        split_registry,protocols,uncertain=audit_calibration(parent_info,a,data,endpoint_partitions(a))
        stage='endpoint'
    else:
        raise ValueError('use a representation parent for base dynamics or a fitted endpoint parent for calibration')
    audit_endpoint_programs(model.world,a)
    model.eval().requires_grad_(False)
    if stage=='base_transition':
        for name,parameter in model.world.transition.named_parameters():
            parameter.requires_grad_(name.startswith('drift_') or name=='protocol_weights')
    else:
        model.world.transition.requires_grad_(True)
        model.world.transition.set_spatial_effect(bool(model.world.spatial_endpoint_fitted))
    if model.action_encoder is not None:
        model.action_encoder.requires_grad_(True)
    initial=_cpu_state(model.world.transition)
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=config.lr)
    scaler=torch.amp.GradScaler('cuda',enabled=config.precision=='fp16')
    rng=np.random.default_rng(config.seed)
    mode = path_batching if supports_batching(model,a,config) else 'serial'
    with (frozen_rows(model,a,stats,config,device) if mode=='cache' else nullcontext()) as cache:
        def objective(chains, generator):
            return path_objective(model,a,chains,stats,config,device,generator,mode,cache)

        history=[];best=float('inf');chosen=None
        for i in range(1,config.steps+1):
            opt.zero_grad(set_to_none=True)
            for _ in range(config.accumulation_steps):
                samples=[]
                for j in rng.choice(len(train),size=min(len(train),config.batch),replace=False):
                    chain=train[j]
                    start=rng.integers(len(chain))
                    samples.append(chain[start:start+horizon])
                with _autocast(config,device):
                    loss=objective(samples,rng)
                if not torch.isfinite(loss): raise ValueError('nonfinite trajectory objective')
                scaler.scale(loss/config.accumulation_steps).backward()
            _optimizer_step(model,opt,scaler)
            if i==config.steps or i%config.eval_every==0:
                vrng=np.random.default_rng(config.seed+1)
                with torch.no_grad():
                    value=float(objective(valid,vrng))
                history.append(dict(step=i,train=float(loss.detach()),validation=value))
                if value<best:
                    best=value;chosen=_cpu_state(model)
    if chosen is None: raise ValueError('no finite validation trajectory')
    model.load_state_dict(chosen)
    info=dict(parent_info)
    until=np.flatnonzero(a.splits!='test')
    def combined(existing,additional):return sorted(set(existing)|set(additional))
    reg=_physical_registry(a,until)
    for k,v in parent_info.get('physical_identity_registry',{}).items():reg[k]=combined(reg.get(k,[]),v)
    info.update(stage=stage,world_state=_cpu_state(model.world),history=history,trajectory_horizon=horizon,
                schema=a.schema(),archive_hash=file_hash(data),parent_hash=file_hash(parent),
                physical_identity_registry=reg,train_groups=combined(parent_info['train_groups'],a.groups[a.splits=='train']),
                val_groups=combined(parent_info['val_groups'],a.groups[a.splits=='val']),protocol=a.protocol)
    info['schema']['paired_names']=parent_info['schema']['paired_names']
    used=set(a.sources[until])|set(a.target_ids[until])
    for role in ('train','val'):
        select=a.splits==role
        info[role+'_populations']=combined(parent_info.get(role+'_populations',[]),set(a.sources[select])|set(a.target_ids[select]))
    if stage=='base_transition':
        info['used_populations']=combined(info['used_populations'],used)
        # Restore precisely the parameters actually learned in 1B for a matched reset.
        info['base_initial_state']={k:initial[k] for k,p in model.world.transition.named_parameters()
                                    if not torch.equal(initial[k],p.detach().cpu())}
    else:
        info.update(action_state=_cpu_state(model.action_encoder),endpoint_partitions=split_registry,
                    partition_protocols=protocols,legacy_unassigned_partitions=uncertain,
                    endpoint_used_populations=combined(info['endpoint_used_populations'],used))
        for r in ("train","val"):
            info[r+"_populations"]=split_registry[r]["population"]
    save(out,info)
    return history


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
