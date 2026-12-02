"""Staged optimization with frozen coordinates and explicit experimental units."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import copy
import hashlib
import json
import numpy as np
import torch
from .config import WorldConfig
from .model import LatentWorld
from .data import Archive, GeneStats
from .objectives import representation_loss, endpoint_loss, spatial_endpoint_loss
from src.drug.action import ActionConfig
from src.drug.model import ConditionedExperiment
from src.runtime import setup

FORMAT = 'lcwm.world.v5'
WORLD_KEYS = ('feature_names','expression_unit','observation_unit','species','normalization_target_sum','context_names','paired_names','program_signature')


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 1000
    batch: int = 8
    cap: int = 128
    lr: float = 3e-4
    seed: int = 7
    device: str = 'cpu'
    eval_every: int = 50
    flow_steps: int = 6
    spatial_weight: float = .5
    relation_weight: float = .25
    paired_weight: float = .1
    structure_weight: float = .1
    control_weight: float = .5
    spatial_endpoint_weight: float = 0.
    spatial_mode: str = 'real'
    spatial_fraction: float = -1.
    accumulation_steps: int = 1
    precision: str = 'fp32'

    def __post_init__(self):
        if min(self.steps,self.batch,self.cap,self.eval_every,self.flow_steps,self.accumulation_steps)<1 or not np.isfinite(self.lr) or self.lr<=0:
            raise ValueError('training config')
        weights=(self.spatial_weight,self.relation_weight,self.paired_weight,self.structure_weight,self.control_weight,self.spatial_endpoint_weight)
        if not all(np.isfinite(w) and w>=0 for w in weights) or self.spatial_mode not in ('real','shuffle','off'):
            raise ValueError('objective weights/spatial mode')
        if self.spatial_fraction!=-1 and not 0<=self.spatial_fraction<=1:
            raise ValueError('spatial_fraction: -1 or [0,1]')
        if self.precision not in ('fp32','bf16','fp16'):
            raise ValueError('precision')
        if self.precision=='fp16' and not self.device.startswith('cuda'):
            raise ValueError('fp16 training requires CUDA; use fp32 or bf16 on CPU')
        if self.spatial_endpoint_weight and self.spatial_mode!='real':
            raise ValueError('spatial endpoint calibration requires spatial_mode=real; off/shuffle are separate non-spatial-supervision ablations')


def _safe_payload(value):
    """Keep metadata compatible with torch's restricted weights-only loader."""
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,dict): return {str(k):_safe_payload(v) for k,v in value.items()}
    if isinstance(value,list): return [_safe_payload(v) for v in value]
    if isinstance(value,tuple): return tuple(_safe_payload(v) for v in value)
    return value


def save(path,payload):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp'); torch.save(_safe_payload(payload),temp); temp.replace(path)


def read(path,device='cpu'):
    p=torch.load(path,map_location=device,weights_only=True)
    if p.get('format')!=FORMAT:
        raise ValueError('v5 checkpoint required; earlier architectures must be retrained')
    return p


def file_hash(path):
    path=Path(path); h=hashlib.sha256()
    files=sorted(path.glob('*.npy')) if path.is_dir() else [path]
    for f in files:
        if path.is_dir(): h.update(f.name.encode()+b'\0')
        with f.open('rb') as stream:
            for block in iter(lambda:stream.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def _cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def _autocast(cfg,device):
    dtype=torch.bfloat16 if cfg.precision=='bf16' else torch.float16
    return torch.autocast(device_type=device.type,dtype=dtype,enabled=cfg.precision!='fp32')


def _optimizer_step(model,opt,scaler):
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    scaler.step(opt); scaler.update()


def representation_objective(model,source,cfg):
    return representation_loss(model,source,spatial_weight=cfg.spatial_weight,relation_weight=cfg.relation_weight,
                               paired_weight=cfg.paired_weight,spatial_mode=cfg.spatial_mode,structure_weight=cfg.structure_weight)


def model_config(archive,small=False):
    kw=dict(context_dim=archive.context_dim,paired_dim=archive.paired_dim,group_aux_dim=archive.group_aux_dim)
    c=WorldConfig.small(archive.genes,**kw) if small else WorldConfig.base(archive.genes,**kw)
    if archive.gene_groups is not None: c=replace(c,groups=int(archive.gene_groups.max())+1)
    if 'program_matrix' in archive.data:
        k=archive.data['program_matrix'].shape[1]
        if archive.gene_groups is not None and k!=c.groups: raise ValueError('gene_groups/program count mismatch')
        c=replace(c,groups=k)
    return c


def rows(a,role,b):
    ids=a.indices(role)
    for start in range(0,len(ids),b): yield ids[start:start+b]


def schema_for_world(a):
    return {k:a.schema()[k] for k in WORLD_KEYS}


@torch.no_grad()
def calibrate(model,a,stats,cfg,device):
    model.eval(); total=0; d=model.config.latent
    sm=torch.zeros(d,device=device,dtype=torch.float64); sq=sm.clone()
    rng=np.random.default_rng(cfg.seed+555)
    for ix in rows(a,'train',cfg.batch):
        source=a.batch(ix,stats,device,cfg.cap,rng)['source']; z=model.encode(source)[source['valid']].double()
        sm+=z.sum(0); sq+=z.square().sum(0); total+=len(z)
    if total<2: raise ValueError('calibration requires >1 observation')
    mu=sm/total; sd=(sq/total-mu.square()).clamp_min(1e-4).sqrt()
    if model.config.anchor_programs:
        # Preserve the exact program coordinates used by the static operators.
        mu[:model.config.groups]=0.; sd[:model.config.groups]=1.
    model.latent_mean.copy_(mu); model.latent_std.copy_(sd); model.calibrated.fill_(True)


@torch.no_grad()
def repr_val(model,a,stats,cfg,device):
    model.eval(); vals=[]
    with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
        torch.manual_seed(cfg.seed+103); rng=np.random.default_rng(cfg.seed+104)
        for ix in rows(a,'val',cfg.batch):
            loss,_=representation_objective(model,a.batch(ix,stats,device,cfg.cap,rng)['source'],cfg)
            vals.extend([float(loss)]*len(ix))
    return float(np.mean(vals))


class StaticSampler:
    def __init__(self,a,fraction):
        self.ids=a.indices('train'); self.fraction=fraction
        spatial=a.data.get('coord_valid',a.data['source_valid']).any(1) if 'coords' in a.data else np.zeros(a.n,bool)
        self.spatial=self.ids[spatial[self.ids]]; self.rna=self.ids[~spatial[self.ids]]
        if fraction!=-1 and ((fraction>0 and not len(self.spatial)) or (fraction<1 and not len(self.rna))):
            raise ValueError('spatial_fraction incompatible with training strata')
    def sample(self,b,rng):
        if self.fraction==-1: return rng.choice(self.ids,min(b,len(self.ids)),replace=False)
        n=int(round(b*self.fraction)); k=b-n
        ix=np.concatenate([rng.choice(self.spatial,min(n,len(self.spatial)),replace=False),rng.choice(self.rna,min(k,len(self.rna)),replace=False)])
        if not len(ix): raise ValueError('empty stratified batch; increase batch size or change fraction')
        return rng.permutation(ix)


def _physical_registry(a,selected):
    d=a.data; registry={}
    fallback=d.get('study_id',np.full(a.n,'unspecified'))
    for role in ('source','target'):
        for field in ('sample_id','donor_id','section_id'):
            k=f'{role}_{field}'
            if k in d:
                ds=d.get(f'{role}_dataset_id',fallback)
                registry[k]=sorted({str(ds[i])+'::'+str(d[k][i]) for i in selected if str(d[k][i])})
        k=f'{role}_canonical_donor_id'
        if k in d:
            registry[k]=sorted({'canonical::'+str(d[k][i]) for i in selected if str(d[k][i])})
    if 'control_id' in d:
        ds=d.get('control_dataset_id',d.get('source_dataset_id',fallback))
        registry['control_sample_id']=sorted({str(ds[i])+'::'+str(d['control_id'][i]) for i in selected if str(d['control_id'][i])})
    return registry


def endpoint_partitions(a,roles=("train","val","test")):
    """Exact identities by endpoint split, including blind IDs without any test outcomes."""
    from .evaluation import _descriptor_signature, _physical_sets
    registry = {}
    for role in roles:
        rows = a.indices(role)
        active = rows[a.data["active"][rows]]
        ids = _physical_sets(_physical_registry(a, rows))
        ids.update(group=set(a.groups[rows]),population=set(a.sources[rows])|set(a.target_ids[rows]),
                   background=set(a.data["background_id"][rows]), condition=set(a.data["condition_id"][active]),
                   family=set(a.data["family_id"][active]), descriptor={_descriptor_signature(a,i) for i in active})
        registry[role] = {k:sorted(map(str,v)) for k,v in ids.items()}
    return registry


def pretrain(data,out,config=TrainConfig(),small=False,world_config=None):
    a=Archive(data,'static'); device=setup(config.seed,config.device); stats=GeneStats.fit(a)
    c=world_config or model_config(a,small)
    if (c.genes,c.context_dim,c.paired_dim,c.group_aux_dim)!=(a.genes,a.context_dim,a.paired_dim,a.group_aux_dim): raise ValueError('WorldConfig/input dimensions')
    model=LatentWorld(c,a.gene_groups,a.data.get('program_matrix')).to(device)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=config.lr)
    scaler=torch.amp.GradScaler('cuda',enabled=config.precision=='fp16')
    rng=np.random.default_rng(config.seed); sampler=StaticSampler(a,config.spatial_fraction)
    hist=[]; best=float('inf'); state=None
    for step in range(1,config.steps+1):
        model.train(); opt.zero_grad(set_to_none=True)
        for _ in range(config.accumulation_steps):
            ix=sampler.sample(config.batch,rng); src=a.batch(ix,stats,device,config.cap,rng)['source']
            with _autocast(config,device): loss,parts=representation_objective(model,src,config)
            if not torch.isfinite(loss): raise RuntimeError('nonfinite pretrain loss')
            scaler.scale(loss/config.accumulation_steps).backward()
        _optimizer_step(model,opt,scaler); model.ema()
        if step%config.eval_every==0 or step==config.steps:
            val=repr_val(model,a,stats,config,device)
            hist.append(dict(step=step,train=float(loss.detach()),val=val,**{k:float(v.detach()) for k,v in parts.items()}))
            if val<best: best=val; state=_cpu_state(model)
    model.load_state_dict(state); calibrate(model,a,stats,config,device)
    p=dict(format=FORMAT,stage='representation',world_config=c.to_dict(),gene_groups=model.encoder.gene_groups.cpu().tolist(),
           program_matrix=a.data['program_matrix'].tolist() if 'program_matrix' in a.data else None,
           program_semantics=model.encoder.program_semantics,world_state=_cpu_state(model),stats=stats.state(),schema=schema_for_world(a),
           train_groups=sorted(set(a.groups[a.splits=='train'].tolist())),val_groups=sorted(set(a.groups[a.splits=='val'].tolist())),
           used_populations=sorted(set(a.sources[a.splits!='test'].tolist())),physical_identity_registry=_physical_registry(a,np.flatnonzero(a.splits!='test')),
           provenance_audit=a.provenance_audit,archive_hash=file_hash(data),history=hist,train_config=asdict(config),
           parameters=model.parameter_counts(),data_status='synthetic' if a.species=='abstract' else 'user_supplied_unvalidated_effects')
    if a.group_aux_dim or a.paired_dim:
        p['measurement_names']=a.data.get('group_aux_names',a.data.get('paired_names')).tolist()
    if a.group_aux_dim:
        used=(a.splits!='test') & a.data['group_aux_mask'].any(1)
        p['used_populations']=sorted(set(p['used_populations']) | set(a.data['group_aux_source_id'][used]))
    save(out,p); return hist


def load_world(p,device):
    m=LatentWorld(WorldConfig(**p['world_config']),p['gene_groups'],p.get('program_matrix')).to(device)
    m.load_state_dict(p['world_state']); return m


def load_experiment(path,device='cpu'):
    p=read(path,device)
    if p['stage']!='endpoint': raise ValueError('endpoint checkpoint needed')
    m=ConditionedExperiment(load_world(p,device),ActionConfig(**p['action_config']),p['schema']['source_kind']).to(device)
    m.action_encoder.load_state_dict(p['action_state']); m.eval()
    return m,p,GeneStats(**p['stats'])


def audit_parent(p,a):
    from .multimodal import validate_query_schema
    if p['stage'] not in ('representation','base_transition'):
        raise ValueError('representation checkpoint or input schema mismatch')
    validate_query_schema(schema_for_world(a),{k:p['schema'][k] for k in WORLD_KEYS})
    if a.gene_groups is not None and a.gene_groups.tolist()!=p['gene_groups']: raise ValueError('gene grouping differs')
    held=a.splits!='train'
    if (set(p['train_groups'])|set(p['val_groups']))&set(a.groups[held]) or set(p['used_populations'])&(set(a.sources[held])|set(a.target_ids[held])):
        raise ValueError('pretraining leaks endpoint held-out biological units')
    registry=_physical_registry(a,np.flatnonzero(held)); previous=p.get('physical_identity_registry',{})
    # Compare both source and target with every earlier role; identity is physical.
    for field in ('sample_id','donor_id','section_id'):
        seen=set().union(*(set(v) for k,v in previous.items() if k.endswith(field)))
        current=set().union(*(set(v) for k,v in registry.items() if k.endswith(field)))
        if seen&current: raise ValueError('pretraining physical identity leaks endpoint held-out '+field)


@torch.no_grad()
def endpoint_val(m,a,stats,cfg,device):
    from .evaluation import distribution_metrics
    m.eval(); vals=[]
    with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
        torch.manual_seed(cfg.seed+203); rng=np.random.default_rng(cfg.seed+204)
        for ix in rows(a,'val',cfg.batch):
            batch=a.batch(ix,stats,device,cfg.cap,rng)
            x=m(batch['source'],batch['condition'],n=min(cfg.cap,64),steps=cfg.flow_steps,spatial_mode=cfg.spatial_mode)['expression']
            vals.extend(distribution_metrics(x,batch['target'],batch['source'])['energy'])
    return float(np.mean(vals))


def _support(a,max_actions=2048):
    d=a.data; selected=a.indices('train'); features=[]; masks=[]; seen=set(); doses={}; names=[]
    for key in sorted(a.action_blocks): names.extend([key+':'+x for x in a.action_names[key]])
    for i in selected:
        if not bool(d['active'][i]): continue
        f=np.concatenate([d['action_'+k+'_x'][i] for k in sorted(a.action_blocks)]).astype(np.float32)
        mask=np.concatenate([d['action_'+k+'_mask'][i] for k in sorted(a.action_blocks)])
        f=np.where(mask,f,0); signature=hashlib.sha256(f.tobytes()+mask.tobytes()).hexdigest()
        if signature not in seen and len(features)<max_actions:
            features.append(f.tolist()); masks.append(mask.tolist())
        seen.add(signature)
        key=str(d['condition_id'][i]); value=float(d['intensity'][i]); lo,hi=doses.get(key,(value,value)); doses[key]=[min(lo,value),max(hi,value)]
    return {'feature_names':names,'features':features,'masks':masks,'dose_ranges':doses,'backgrounds':sorted(set(d['background_id'][selected].tolist())),
            'truncated':len(seen)>len(features),'metric_semantics':'descriptor distance is an OOD diagnostic, not calibrated confidence'}


def audit_endpoint_programs(model,a):
    if not model.config.anchor_programs: return {'status':'unanchored_ablation'}
    w=model.encoder.program_matrix.detach().cpu().numpy()
    denominator=np.abs(w).sum(0)
    minimum=1.
    for i in range(a.n):
        panel=a.data['source_observed'][i]
        if panel.ndim==2: panel=panel[a.data['source_valid'][i]][0]
        coverage=panel.astype(np.float32)@np.abs(w)/denominator
        if (coverage==0).any():
            raise ValueError(f'endpoint row {i} has completely unobserved programs; use a fixed program schema covered by every endpoint panel')
        minimum=min(minimum,float(coverage.min()))
    return {'status':'all_endpoint_programs_have_observed_support','minimum_program_coverage':minimum,
            'interpretation':'partial programs are measured-subset statistics, not fully observed pathway activity'}


def fit_endpoint(data,parent,out,config=TrainConfig(),*,transfer='inherit'):
    a=Archive(data,'endpoint'); device=setup(config.seed,config.device); p=read(parent,device); audit_parent(p,a)
    if a.source_kind=='pretreatment' and not (~a.data['active'][a.indices('train')]).any():
        raise ValueError('pretreatment needs observed untreated endpoint rows to learn control drift')
    stats=GeneStats(**p['stats']); model=load_world(p,device); model.freeze_representation()
    if transfer not in ('inherit','reset','freeze') or (transfer!='inherit' and p['stage']!='base_transition'):
        raise ValueError('reset/freeze requires a fitted base_transition checkpoint')
    frozen_clock=None
    if p['stage']=='base_transition':
        learned=dict(model.transition.named_parameters())
        with torch.no_grad():
            for name,initial in p['base_initial_state'].items():
                if transfer=='reset': learned[name].copy_(initial)
                if transfer=='freeze':
                    if name=='protocol_weights':
                        # Untreated histories supervise only known duration and elapsed time.
                        frozen_clock=learned[name][:2].detach().clone()
                    else:
                        learned[name].requires_grad_(False)
    program_audit=audit_endpoint_programs(model,a)
    if config.spatial_endpoint_weight>0:
        if not model.config.anchor_programs: raise ValueError('spatial program calibration requires anchored coordinates')
        if 'coords' not in a.data or 'target_coords' not in a.data: raise ValueError('spatial endpoint calibration needs observed source and target coordinates')
        for key,prefix in (('coord_valid','source'),('target_coord_valid','target')):
            cv=a.data.get(key,a.data[prefix+'_valid'])
            if not np.array_equal(cv,a.data[prefix+'_valid']) or not (cv.sum(1)>1).all(): raise ValueError('all spatial calibration rows need intact observed graphs with >=2 nodes')
        model.config=replace(model.config,spatial_effect=True); model.transition.set_spatial_effect(True)
    else:
        model.config=replace(model.config,spatial_effect=False); model.transition.set_spatial_effect(False)
    ac=ActionConfig(a.action_blocks,dim=model.config.action_dim,heads=4 if model.config.action_dim%4==0 else 1,depth=3)
    m=ConditionedExperiment(model,ac,a.source_kind).to(device)
    opt=torch.optim.AdamW([q for q in m.parameters() if q.requires_grad],lr=config.lr)
    scaler=torch.amp.GradScaler('cuda',enabled=config.precision=='fp16')
    rng=np.random.default_rng(config.seed); ids=a.indices('train'); hist=[]; best=float('inf'); state=None
    for step in range(1,config.steps+1):
        m.train(); model.freeze_representation(); opt.zero_grad(set_to_none=True)
        for _ in range(config.accumulation_steps):
            ix=rng.choice(ids,min(config.batch,len(ids)),replace=False); batch=a.batch(ix,stats,device,config.cap,rng)
            action=m.action(batch['condition']); reference=m.reference(batch['condition'])
            with _autocast(config,device):
                loss,parts=endpoint_loss(model,batch['source'],batch['target'],action,null_action=reference,
                                         source_kind=a.source_kind,spatial_mode=config.spatial_mode)
                control=loss.new_zeros(())
                if config.control_weight and a.source_kind=='contemporaneous_control':
                    control,_=endpoint_loss(model,batch['source'],batch['source'],reference,null_action=reference,
                                             source_kind=a.source_kind,spatial_mode=config.spatial_mode)
                    loss=loss+config.control_weight*control
                spatial=loss.new_zeros(())
                if config.spatial_endpoint_weight:
                    spatial=spatial_endpoint_loss(model,batch['source'],batch['target'],action,reference,a.source_kind)
                    loss=loss+config.spatial_endpoint_weight*spatial
            if not torch.isfinite(loss): raise RuntimeError('nonfinite endpoint loss')
            scaler.scale(loss/config.accumulation_steps).backward()
        _optimizer_step(m,opt,scaler)
        if frozen_clock is not None:
            with torch.no_grad(): model.transition.protocol_weights[:2].copy_(frozen_clock)
        if step%config.eval_every==0 or step==config.steps:
            val=endpoint_val(m,a,stats,config,device)
            hist.append(dict(step=step,train=float(loss.detach()),val_energy=val,control=float(control.detach()),spatial_endpoint=float(spatial.detach()),**{k:float(v.detach()) for k,v in parts.items()}))
            if val<best: best=val; state=_cpu_state(m)
    m.load_state_dict(state); m.eval(); model.spatial_endpoint_fitted.fill_(config.spatial_endpoint_weight>0)
    used=np.flatnonzero(a.splits!='test')
    train_pop=sorted(set(a.sources[a.splits=='train'])|set(a.target_ids[a.splits=='train']))
    val_pop=sorted(set(a.sources[a.splits=='val'])|set(a.target_ids[a.splits=='val']))
    result=dict(format=FORMAT,stage='endpoint',world_config=model.config.to_dict(),action_config=ac.to_dict(),
                gene_groups=model.encoder.gene_groups.cpu().tolist(),program_matrix=p.get('program_matrix'),program_semantics=p.get('program_semantics'),
                world_state=_cpu_state(model),action_state=_cpu_state(m.action_encoder),stats=stats.state(),schema=a.schema(),protocol=a.protocol,
                train_groups=sorted(set(a.groups[a.splits=='train'].tolist())),val_groups=sorted(set(a.groups[a.splits=='val'].tolist())),
                train_populations=train_pop,val_populations=val_pop,endpoint_used_populations=sorted(set(train_pop)|set(val_pop)),
                physical_identity_registry=_physical_registry(a,used),pretrain_physical_identity_registry=p.get('physical_identity_registry',{}),
                provenance_audit=a.provenance_audit,archive_hash=file_hash(data),parent_hash=file_hash(parent),
                pretrain_used_groups=sorted(set(p['train_groups'])|set(p['val_groups'])),pretrain_used_populations=p['used_populations'],
                history=hist,train_config=asdict(config),parameters=model.parameter_counts(),action_support=_support(a),
                program_support_audit=program_audit,spatial_endpoint_supervision=bool(config.spatial_endpoint_weight),data_status='synthetic' if a.species=='abstract' else 'user_supplied_unvalidated_effects',
                sample_semantics='exchangeable_centered_population' if model.config.center_samples else 'conditional_independent_population')
    if p['stage']=='base_transition':
        result.update(base_transfer=transfer,base_parent_hash=file_hash(parent))
    result['endpoint_partitions']=endpoint_partitions(a)
    result['partition_protocols']=[a.protocol]
    result['schema']['paired_names']=p['schema']['paired_names']
    if 'measurement_names' in p: result['measurement_names']=p['measurement_names']
    save(out,result); return hist
