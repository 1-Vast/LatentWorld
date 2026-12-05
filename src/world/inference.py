"""Source-only endpoint generation and fixed-topology spatial scenarios."""
from pathlib import Path
import numpy as np
import torch
from .data import Archive, observed_rows
from .multimodal import validate_query_schema
from .progress import ProgressHead
from .training import load_experiment
from .objectives import require_endpoint_program_support
from src.runtime import setup


@torch.no_grad()
def predict(checkpoint,query,out,device='cpu',seed=7,draws=128,steps=12,batch_size=8,*,progress_head=None,progress_level=None):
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
