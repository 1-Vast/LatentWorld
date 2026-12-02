"""Learn and reuse the same latent transition on linked population observations."""
from pathlib import Path

import numpy as np
import torch

from src.drug.model import ConditionedExperiment
from src.runtime import setup
from .blocks import masked_mean
from .data import Archive, GeneStats
from .multimodal import validate_query_schema
from .objectives import require_endpoint_program_support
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
    from .evaluation import _physical_sets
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


def advance(model,state,batch,kind):
    cond=batch['condition']
    meta=batch['source']
    return model.world.step(state,model.action(cond),model.reference(cond),
                            elapsed_hours=meta.get('elapsed_hours'),event=meta['event'],source_kind=kind)


def _path_loss(model,archive,ix,stats,config,device,rng):
    """Only the first observation initializes an open path. Targets have no gradient."""
    loss=0.
    for h,row in enumerate(ix):
        batch=archive.batch([row],stats,device,config.cap,rng)
        src,target=batch['source'],batch['target']
        require_endpoint_program_support(model.world,src,target)
        if h==0:
            state=model.world.initial_state(src)
        state=advance(model,state,batch,archive.source_kind if archive.data['step_index'][row]==0 else 'pretreatment')
        with torch.no_grad():
            z=masked_mean(model.world.normalize(model.world.encode(target)),target['valid'])
            y=masked_mean(target['x'],target['valid'])
        yhat=masked_mean(model.world.decode(state['z']),state['valid'])
        observed=target['observed'].any(1)
        loss=loss+(model.world.state_mean(state)-z).square().mean()+(yhat-y).square()[observed].mean()
    return loss/len(ix)


def fit_transition(data,parent,out,config=TrainConfig(),*,horizon=2):
    """Fit real untreated edges (1B), or calibrate a fitted drug model on real sequences (2B)."""
    if type(horizon)!=int or horizon<1:
        raise ValueError('positive integer horizon required')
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
                loss=torch.stack([_path_loss(model,a,s,stats,config,device,rng) for s in samples]).mean()
            if not torch.isfinite(loss): raise ValueError('nonfinite trajectory objective')
            scaler.scale(loss/config.accumulation_steps).backward()
        _optimizer_step(model,opt,scaler)
        if i==config.steps or i%config.eval_every==0:
            vrng=np.random.default_rng(config.seed+1)
            with torch.no_grad():
                value=float(torch.stack([_path_loss(model,a,s,stats,config,device,vrng) for s in valid]).mean())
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


@torch.no_grad()
def predict_rollout(checkpoint,query,out,device='cpu',seed=7,progress_head=None,progress_level=None):
    dev=setup(seed,device)
    model,p,stats=load_stepper(checkpoint,dev)
    a=Archive(query,'query')
    validate_query_schema(a.schema(),p['schema'])
    if not a.trajectories:raise ValueError('declare an ordered query schedule')
    if (progress_head is None)!=(progress_level is None):raise ValueError('supply both progress head and level')
    if progress_head is not None:
        from .progress import ProgressHead
        clock=ProgressHead.load(progress_head,level=progress_level)
    values={k:[None]*a.n for k in ('expression_mean','latent_mean')}
    if 'source_time_hours' in a.data:
        values['predicted_time_hours']=[np.nan]*a.n
    for chain in a.trajectories:
        first=int(chain[0])
        # Repeated query rows are condition records for one source, never future measurements.
        for key in ('source_x','source_observed','source_valid','source_id','coords','coord_valid','paired_x','paired_mask',
                    'context_x','context_mask','background_id'):
            if key in a.data:
                v=a.data[key]
                for row in chain[1:]:
                    same=np.array_equal(v[first],v[row],equal_nan=True) if v.dtype.kind=='f' else np.array_equal(v[first],v[row])
                    if not same:raise ValueError('a rollout query must repeat one starting population and background: '+key)
        if progress_head is not None:
            from .data import observed_rows
            result=clock.summarize(a.data['source_x'][[first]],observed_rows(a.data,'source',[first]),
                                   a.data['source_valid'][[first]],a.features)
            for k,v in result.items():
                field=values.setdefault('initial_progress_'+k,[None]*a.n)
                for row in chain:field[row]=np.asarray(v)[0]
        for h,row in enumerate(chain):
            if h==0:
                b=a.batch([row],stats,dev)
                require_endpoint_program_support(model.world,b['source'],b['source'])
                state=model.world.initial_state(b['source'])
            else:
                b=a.schedule_batch([row],dev)
            state=advance(model,state,b,a.source_kind if h==0 else 'pretreatment')
            if 'source_time_hours' in state:
                values['predicted_time_hours'][row]=float(state['source_time_hours'][0])
            values['latent_mean'][row]=model.world.state_mean(state)[0].cpu().numpy()
            values['expression_mean'][row]=stats.inverse(masked_mean(model.world.decode(state['z']),state['valid']))[0].cpu().numpy()
    destination=Path(out);destination.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination,**{k:np.stack(v) for k,v in values.items()},
                        trajectory_id=a.data['trajectory_id'],step_index=a.data['step_index'],feature_names=a.features)
    return dict(trajectories=len(a.trajectories),steps=a.n,readout='unclipped population mean log-expression')
