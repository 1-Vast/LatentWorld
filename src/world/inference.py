"""Source-only endpoint generation and fixed-topology spatial scenarios."""
from pathlib import Path
import numpy as np
import torch
from .data import Archive
from .training import load_experiment
from .objectives import require_endpoint_program_support
from src.runtime import setup


@torch.no_grad()
def predict(checkpoint,query,out,device='cpu',seed=7,draws=128,steps=12,batch_size=8):
    dev=setup(seed,device); model,p,stats=load_experiment(checkpoint,dev); archive=Archive(query,'query')
    if archive.schema()!=p['schema']: raise ValueError('query schema or endpoint protocol differs from training')
    xs=[]; zs=[]
    for start in range(0,archive.n,batch_size):
        b=archive.batch(np.arange(start,min(start+batch_size,archive.n)),stats,dev)
        require_endpoint_program_support(model.world,b['source'],b['source'])
        generated=model(b['source'],b['condition'],n=draws,steps=steps)
        xs.append(stats.inverse(generated['expression']).cpu().numpy()); zs.append(generated['latent'].cpu().numpy())
    raw=np.concatenate(xs); x=np.maximum(raw,0.); z=np.concatenate(zs)
    path=Path(out); path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,expression=x,unclipped_log_expression=raw,latent=z,population_mean=x.mean(1),feature_names=archive.features,
                        source_observed=(archive.data['source_observed'] if archive.data['source_observed'].ndim==2 else archive.data['source_observed'].any(1)),
                        endpoint_label=archive.endpoint_label,source_kind=archive.source_kind,observation_unit=archive.observation_unit,
                        expression_unit='log1p_normalized',sample_semantics=p.get('sample_semantics','unspecified'),
                        query_id=archive.data.get('query_id',np.asarray([str(i) for i in range(archive.n)])))
    return {'shape':list(x.shape),'data_status':p.get('data_status'),'sample_semantics':p.get('sample_semantics'),
            'negative_log_values_projected_to_zero':int((raw<0).sum()),
            'interpretation':'population endpoint samples, no observed cell lineage; unmeasured-gene outputs are unvalidated imputation'}


@torch.no_grad()
def predict_spatial(checkpoint,query,out,device='cpu',seed=7,allow_experimental=False):
    dev=setup(seed,device); model,p,stats=load_experiment(checkpoint,dev); archive=Archive(query,'query')
    if archive.schema()!=p['schema']: raise ValueError('spatial query schema differs from training')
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
