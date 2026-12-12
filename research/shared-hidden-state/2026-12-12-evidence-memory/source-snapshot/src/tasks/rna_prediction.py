"""Read out future RNA from latent states and conditional endpoint samples."""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.runtime import setup
from src.world.blocks import CrossBlock, masked_mean
from src.world.data import Archive, QUERY_SOURCE_IDS, observed_rows
from src.world.encoder import validate_query_schema
from src.world.objectives import require_endpoint_program_support
from src.world.physical_time import ProgressHead


class DecoderResidual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * width, width))

    def forward(self, x):
        return x + self.net(self.norm(x))


class RepresentationDecoder(nn.Module):
    """Predict standardized log-expression, not a raw-count likelihood.

    Optional explicit latent corruption borrows a RAE robustness principle.
    Default forward is deterministic even in train mode when dropout is zero.
    """

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.input = nn.Linear(c.latent, c.width)
        self.blocks = nn.ModuleList([DecoderResidual(c.width, c.dropout) for _ in range(c.decoder_depth)])
        self.output = nn.Sequential(nn.LayerNorm(c.width), nn.Linear(c.width, c.genes))
        self.skip = nn.Linear(c.latent, c.genes, bias=False)

    def forward(self, z, noise_std=0.0):
        if z.shape[-1] != self.c.latent:
            raise ValueError('decoder expects final latent dimension')
        if isinstance(noise_std, bool) or not isinstance(noise_std, (int, float)) or not math.isfinite(noise_std) or noise_std < 0:
            raise ValueError('noise_std must be finite and nonnegative')
        if self.training and noise_std:
            z = z + noise_std * torch.randn_like(z)
        h = self.input(z)
        for block in self.blocks:
            h = block(h)
        return self.output(h) + self.skip(z)


class LatentFlow(nn.Module):
    """Conditional noise-to-endpoint flow; tau is never biological time.

    Queries independently share source/action memory. World-level optional
    centering subsequently couples sample draws; this module does not center.
    Neither mode defines a cell-indexed joint spatial trajectory.
    """

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.input = nn.Linear(c.latent, c.width)
        self.register_buffer('frequencies', torch.tensor([1., 2., 4., 8.]))
        self.time = nn.Sequential(nn.Linear(9, c.width), nn.SiLU(), nn.Linear(c.width, c.width))
        self.blocks = nn.ModuleList([CrossBlock(c.width, c.heads, c.dropout) for _ in range(c.flow_depth)])
        self.output = nn.Sequential(nn.LayerNorm(c.width), nn.Linear(c.width, c.latent))

    def forward(self, r, tau, memory):
        if r.ndim != 3 or r.shape[-1] != self.c.latent or tau.shape != (*r.shape[:2], 1):
            raise ValueError('flow residual [B,N,latent] and tau [B,N,1]')
        if memory.ndim != 3 or memory.shape[0] != r.shape[0] or memory.shape[1] < 1 or memory.shape[2] != self.c.width:
            raise ValueError('flow memory [B,M,width]')
        if not torch.isfinite(r).all() or not torch.isfinite(tau).all() or not torch.isfinite(memory).all():
            raise ValueError('nonfinite flow inputs')
        if (tau < -1e-6).any() or (tau > 1 + 1e-6).any():
            raise ValueError('generative tau must lie in [0,1]')
        phase = math.pi * tau * self.frequencies.to(tau.dtype)
        t = torch.cat((tau, torch.sin(phase), torch.cos(phase)), dim=-1)
        h = self.input(r) + self.time(t)
        for block in self.blocks:
            h = block(h, memory)
        return self.output(h)

    def sample(self, memory, n, steps=12, noise=None):
        if type(n) is not int or type(steps) is not int or n < 1 or steps < 1:
            raise ValueError('positive integer n/steps')
        if memory.ndim != 3 or memory.shape[-1] != self.c.width or memory.shape[1] < 1:
            raise ValueError('flow memory [B,M,width]')
        b = memory.shape[0]
        shape = (b, n, self.c.latent)
        x = torch.randn(shape, device=memory.device, dtype=memory.dtype) if noise is None else noise
        if x.shape != shape or x.device != memory.device or x.dtype != memory.dtype or not torch.isfinite(x).all():
            raise ValueError('noise shape/device/dtype/finite values')
        dt = 1 / steps
        for i in range(steps):
            tau = x.new_full((b, n, 1), i * dt)
            velocity = self(x, tau, memory)
            # Heun integrates a GENERATIVE interpolation, not biological time.
            x = x + 0.5 * dt * (velocity + self(x + dt * velocity, tau + dt, memory))
        return x


def decoded_rna_mean(world, state):
    """Decode each latent support point, then average valid cells in model RNA units."""
    return masked_mean(world.decode(state["z"]), state["valid"])


def generate_endpoint(world, source, action, n=64, steps=12, noise=None, null_action=None,
            source_kind='contemporaneous_control', spatial_mode='real'):
    info, memory = world._condition(source, action, null_action, source_kind, spatial_mode)
    residual = world.flow.sample(memory, n, steps, noise)
    if world.config.center_samples:
        # Moment-constrained exchangeable population draws, NOT iid draws.
        # A singleton is the deterministic latent-mean readout.
        residual = residual - residual.mean(1, keepdim=True)
        if n > 1:
            residual = residual * math.sqrt(n / (n - 1))
    z = info['mean'][:, None] + residual
    return {'latent': z, 'expression': world.decode(z), 'anchor': info['mean'],
            'baseline_anchor': masked_mean(info['baseline'], source['valid']),
            'effect_self': masked_mean(info['delta_self'], source['valid']),
            'effect_neighbor': masked_mean(info['delta_neighbor'], source['valid'])}

def generate_spatial(world, source, action, null_action=None, source_kind='contemporaneous_control',
                    allow_experimental=False, spatial_mode='real'):
    """Fixed-source-topology scenario, without births/deaths/migration.

    The fitted flag denotes spatial endpoint supervision, NOT causal validation.
    """
    if source.get('coords') is None:
        raise ValueError('real source coordinates required for a spatial scenario')
    if not bool(world.spatial_endpoint_fitted) and not allow_experimental:
        raise RuntimeError('spatial endpoint branch not fitted; allow_experimental=True is hypothesis generation only')
    info, _ = world._condition(source, action, null_action, source_kind, spatial_mode)
    return {**info, 'expression': world.decode(info['node_mean']),
            'coords': source['coords'], 'valid': source['valid'],
            'experimental': not bool(world.spatial_endpoint_fitted), 'topology': 'fixed_source'}


@torch.no_grad()
def predict(checkpoint,query,out,device='cpu',seed=7,draws=128,steps=12,batch_size=8,*,progress_head=None,progress_level=None):
    from src.world.training import load_experiment

    archive=Archive(query,'query')
    archive.require_single_step_query()
    dev=setup(seed,device); model,p,stats=load_experiment(checkpoint,dev)
    validate_query_schema(archive.schema(),p['schema'])
    if (progress_head is None)!=(progress_level is None):
        raise ValueError('provide both progress_head and progress_level')
    head=ProgressHead.load(progress_head,level=progress_level) if progress_head is not None else None
    if head is not None and head.level=='cell' and archive.observation_unit!='cell':
        raise ValueError('a cell-level progress head requires cell observations')
    auxiliary={}
    xs=[]; zs=[]
    for start in range(0,archive.n,batch_size):
        rows=np.arange(start,min(start+batch_size,archive.n))
        b=archive.batch(rows,stats,dev)
        require_endpoint_program_support(model.world,b['source'],b['source'])
        generated=model(b['source'],b['condition'],n=draws,steps=steps)
        xs.append(stats.inverse(generated['expression']).cpu().numpy()); zs.append(generated['latent'].cpu().numpy())
        if head is not None:
            data=archive.data
            progress=head.summarize(data['source_x'][rows],observed_rows(data,'source',rows),data['source_valid'][rows],archive.features)
            for key,value in progress.items():
                auxiliary.setdefault('source_progress_'+key,[]).append(value)
        readout=model.world.population.rna_to_paired
        if readout is not None:
            predicted=readout(model.world.encode(b['source'])).masked_fill(~b['source']['valid'][...,None],float('nan'))
            if model.world.config.paired_dim:
                auxiliary.setdefault('source_paired_prediction',[]).append(predicted.cpu().numpy())
            if model.world.config.group_aux_dim:
                auxiliary.setdefault('source_group_aux_prediction',[]).append(predicted.nanmean(1).cpu().numpy())
    extra={key:np.concatenate(values) for key,values in auxiliary.items()}
    if head is not None:
        extra['source_progress_level']=head.level
    if 'source_paired_prediction' in extra:
        extra['paired_names']=np.asarray(p.get('measurement_names',p['schema']['paired_names']))
    if 'source_group_aux_prediction' in extra:
        extra['group_aux_names']=np.asarray(p['measurement_names'])
    raw=np.concatenate(xs); x=np.maximum(raw,0.); z=np.concatenate(zs)
    path=Path(out); path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,expression=x,unclipped_log_expression=raw,latent=z,population_mean=x.mean(1),feature_names=archive.features,
                        source_observed=(archive.data['source_observed'] if archive.data['source_observed'].ndim==2 else archive.data['source_observed'].any(1)),
                        endpoint_label=archive.endpoint_label,source_kind=archive.source_kind,observation_unit=archive.observation_unit,
                        expression_unit='log1p_normalized',sample_semantics=p.get('sample_semantics','unspecified'),
                        query_id=archive.data.get('query_id',np.asarray([str(i) for i in range(archive.n)])),**extra)
    return {'shape':list(x.shape),'data_status':p.get('data_status'),'sample_semantics':p.get('sample_semantics'),
            'negative_log_values_projected_to_zero':int((raw<0).sum()),
            'interpretation':'population endpoint samples, no observed cell lineage; unmeasured-gene outputs are unvalidated imputation'}


@torch.no_grad()
def predict_spatial(checkpoint,query,out,device='cpu',seed=7,allow_experimental=False):
    from src.world.training import load_experiment

    archive=Archive(query,'query')
    archive.require_single_step_query()
    dev=setup(seed,device); model,p,stats=load_experiment(checkpoint,dev)
    validate_query_schema(archive.schema(),p['schema'])
    if 'coords' not in archive.data: raise ValueError('real observed source coordinates are required')
    b=archive.batch(np.arange(archive.n),stats,dev)
    require_endpoint_program_support(model.world,b['source'],b['source'])
    generated=model.world.imagine_spatial(b['source'],model.action(b['condition']),model.reference(b['condition']),
                                          model.source_kind,allow_experimental=allow_experimental)
    path=Path(out); path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,expression=stats.inverse(generated['expression']).clamp_min(0).cpu().numpy(),
                        latent=generated['node_mean'].cpu().numpy(),delta_self=generated['delta_self'].cpu().numpy(),
                        delta_neighbor=generated['delta_neighbor'].cpu().numpy(),coords=generated['coords'].cpu().numpy(),
                        valid=generated['valid'].cpu().numpy(),feature_names=archive.features,observation_unit=archive.observation_unit,
                        experimental=generated['experimental'],topology='fixed_source',source_kind=archive.source_kind)
    return {'shape':list(generated['expression'].shape),'experimental':generated['experimental'],
            'spatial_endpoint_supervised':bool(model.world.spatial_endpoint_fitted),
            'interpretation':'fixed-topology conditional scenario; not an identified same-cell counterfactual or calibrated tissue joint distribution'}


@torch.no_grad()
def predict_rollout(checkpoint,query,out,device='cpu',seed=7,progress_head=None,progress_level=None):
    from src.world.trajectory import advance, load_stepper

    dev=setup(seed,device)
    model,p,stats=load_stepper(checkpoint,dev)
    a=Archive(query,'query')
    validate_query_schema(a.schema(),p['schema'])
    if not a.trajectories:raise ValueError('declare an ordered query schedule')
    if (progress_head is None)!=(progress_level is None):raise ValueError('supply both progress head and level')
    if progress_head is not None:
        clock=ProgressHead.load(progress_head,level=progress_level)
    values={k:[None]*a.n for k in ('expression_mean','latent_mean')}
    if 'source_time_hours' in a.data:
        values['predicted_time_hours']=[np.nan]*a.n
    for chain in a.trajectories:
        first=int(chain[0])
        # Repeated query rows are condition records for one source, never future measurements.
        for key in ('source_x','source_observed','source_valid',*QUERY_SOURCE_IDS,'coords','coord_valid','paired_x','paired_mask',
                    'context_x','context_mask','background_id'):
            if key in a.data:
                v=a.data[key]
                for row in chain[1:]:
                    same=np.array_equal(v[first],v[row],equal_nan=True) if v.dtype.kind=='f' else np.array_equal(v[first],v[row])
                    if not same:raise ValueError('a rollout query must repeat one starting population and background: '+key)
        if progress_head is not None:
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
            values['expression_mean'][row]=stats.inverse(decoded_rna_mean(model.world,state))[0].cpu().numpy()
    destination=Path(out);destination.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination,**{k:np.stack(v) for k,v in values.items()},
                        trajectory_id=a.data['trajectory_id'],step_index=a.data['step_index'],feature_names=a.features)
    return dict(trajectories=len(a.trajectories),steps=a.n,readout='unclipped population mean log-expression')
