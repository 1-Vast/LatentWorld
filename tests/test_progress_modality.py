"""Optional RNA-derived stage and same-cell readouts on the existing world-model inputs."""
from dataclasses import replace
import numpy as np
import pytest
import torch

from src.world.config import WorldConfig
from src.world.data import Archive
from src.tasks.rna_prediction import predict
from src.world.model import LatentWorld
from src.world.objectives import representation_loss
from src.world.physical_time import ProgressHead
from src.world.training import TrainConfig, pretrain, fit_endpoint, model_config, read, save
from validation.synthetic import make


def weights():
    return dict(gene=np.array(['g00','g01']),center=np.zeros(2),scale=np.ones(2),
                basis=np.eye(2),pcscale=np.ones(2),wm=np.array([0.,1.,-.2]),
                wc=np.array([1.,.3,.1]),multiplier=np.array(1.25))


@pytest.mark.parametrize('level',['population','cell'])
def test_progress_uses_measured_cells_and_total_beta_variance(level):
    # The first population observes g00 only, in a reordered input panel.
    x=np.array([[[np.nan,0.],[np.nan,2.],[100.,100.]],[[0.,1.],[2.,3.],[4.,5.]]])
    observed=np.zeros_like(x,dtype=bool)
    observed[0,0:2,1]=True
    valid=np.array([[True,True,False],[True,True,True]])
    out=ProgressHead(weights(),level).summarize(x,observed,valid,['g01','g00'])
    t=np.array([1.]) if level=='population' else np.array([0.,2.])
    m=.01+.98/(1+np.exp(-t))
    var=m*(1-m)/(1+1.25*np.exp(1+.3*t))
    np.testing.assert_allclose(out['mean'][0],m.mean())
    np.testing.assert_allclose(out['variance'][0],var.mean()+m.var())
    assert out['valid_cells'].tolist()==[2,0] and np.isnan(out['mean'][1])
    poison=np.where(observed,x,np.inf)
    assert np.array_equal(ProgressHead(weights(),level).summarize(poison,observed,valid,['g01','g00'])['variance'],
                          out['variance'],equal_nan=True)
    with pytest.raises(ValueError,match='no named gene'):
        ProgressHead(weights(),level).summarize(x,observed,valid,['a','b'])


def test_optional_readout_has_only_measured_same_cell_supervision():
    torch.manual_seed(43)
    config=WorldConfig.small(6,paired_dim=3)
    assert not any('rna_to_paired' in k for k in LatentWorld(config).state_dict())
    model=LatentWorld(replace(config,paired_prediction_weight=.2)).eval()
    x=torch.randn(2,3,6)
    source=dict(x=x,observed=torch.ones_like(x,dtype=torch.bool),valid=torch.ones(2,3,dtype=torch.bool))
    paired=torch.randn(2,3,3)
    mask=paired>0
    source.update(paired=paired.masked_fill(~mask,float('nan')),paired_mask=mask)
    _,parts=representation_loss(model,source)
    out=model.population.rna_to_paired(model.encode(source))
    torch.testing.assert_close(parts['paired_prediction'],(out[mask]-paired[mask]).square().mean())
    parts['paired_prediction'].backward()
    assert model.population.rna_to_paired.weight.grad.abs().sum()>0 and model.encoder.project.weight.grad.abs().sum()>0
    assert model.population.paired_readout.weight.grad is None
    _,parts=representation_loss(model,{**source,'paired_mask':torch.zeros_like(mask)})
    assert parts['paired_prediction']==0


def test_public_prediction_accepts_missing_paired_view_and_reads_original_rna(tmp_path):
    make(tmp_path,55)
    for name in ('static','endpoint','query'):
        path=tmp_path/(name+'.npz')
        with np.load(path) as f:
            data=dict(f)
        if name=='query':
            np.savez(tmp_path/'rna-query.npz',**data)
        vals=data['source_x'][...,:2]
        ok=np.isfinite(vals)&data['source_valid'][...,None]
        data.update(paired_names=np.array(['motifA','motifB']),paired_x=vals.copy(),
                    paired_mask=ok if name!='query' else np.zeros_like(ok))
        np.savez(path,**data)
    arch=Archive(tmp_path/'static.npz','static')
    cfg=replace(model_config(arch,small=True),paired_prediction_weight=.1)
    train=TrainConfig(steps=1,batch=2,cap=24,eval_every=1,flow_steps=1)
    checkpoint=tmp_path/'fit.pt'
    pretrain(tmp_path/'static.npz',tmp_path/'rep.pt',train,world_config=cfg)
    fit_endpoint(tmp_path/'endpoint.npz',tmp_path/'rep.pt',checkpoint,train)
    head_path=tmp_path/'stage.npz'
    np.savez(head_path,**weights())
    for name in ('query','rna-query'):
        predict(checkpoint,tmp_path/(name+'.npz'),tmp_path/(name+'-out.npz'),draws=3,steps=1,
                progress_head=head_path,progress_level='cell')
    with np.load(tmp_path/'query-out.npz') as full,np.load(tmp_path/'rna-query-out.npz') as lean:
        for key in ('expression','latent','source_progress_mean','source_paired_prediction'):
            np.testing.assert_array_equal(lean[key],full[key])
        with np.load(tmp_path/'rna-query.npz') as original:
            x=original['source_x']
            mask=np.broadcast_to(original['source_observed'][:,None,:],x.shape)
            expect=ProgressHead(weights(),'cell').summarize(x,mask,original['source_valid'],original['feature_names'])
        np.testing.assert_allclose(lean['source_progress_mean'],expect['mean'])
        assert list(lean['paired_names'])==['motifA','motifB']
    with np.load(tmp_path/'query.npz') as f:
        wrong=dict(f)
    wrong['paired_names']=wrong['paired_names'][::-1]
    np.savez(tmp_path/'wrong.npz',**wrong)
    with pytest.raises(ValueError,match='schema'):
        predict(checkpoint,tmp_path/'wrong.npz',tmp_path/'bad.npz')
    # Legacy v5 packed no RNA-to-paired parameters and no such config field.
    legacy=read(checkpoint)
    legacy['world_config'].pop('paired_prediction_weight')
    legacy['world_state']={k:v for k,v in legacy['world_state'].items() if 'rna_to_paired' not in k}
    save(tmp_path/'old.pt',legacy)
    predict(tmp_path/'old.pt',tmp_path/'rna-query.npz',tmp_path/'old-out.npz',draws=3,steps=1)
    with np.load(tmp_path/'old-out.npz') as old:
        assert 'source_progress_mean' not in old and 'source_paired_prediction' not in old


def test_group_supervision_is_one_target_per_population_and_never_a_cell_pair(tmp_path):
    d=make(tmp_path,33)
    with np.load(d/'static.npz') as source:
        data=dict(source)
    n=len(data['source_id'])
    data.update(group_aux_names=np.array(['promoter1','promoter2']),
                group_aux_x=np.arange(n*2,dtype='f').reshape(n,2)/n,
                group_aux_mask=np.tile([True,False],(n,1)),
                source_stratum=data['source_id'],group_aux_stratum=data['source_id'],
                group_aux_source_id=np.array([f'ATAC_library_{i}' for i in range(n)]))
    data['group_aux_x'][:,1]=np.nan
    path=d/'static_group.npz'
    np.savez(path,**data)
    a=Archive(path,'static')
    assert a.group_aux_dim==2 and a.paired_dim==0 and a.schema()['paired_names']==[]
    from src.world.data import GeneStats
    s=a.batch([0,1],GeneStats.fit(a),'cpu')['source']
    assert 'paired' not in s and s['group_aux'].shape==(2,2)
    cfg=replace(model_config(a,small=True),paired_prediction_weight=.1)
    world=LatentWorld(cfg).eval()
    z=world.encode(s)
    mean=(world.population.rna_to_paired(z)*s['valid'][...,None]).sum(1)/s['valid'].sum(1,keepdim=True)
    _,metrics=representation_loss(world,s)
    torch.testing.assert_close(metrics['group_prediction'],(s['group_aux'][:,0]-mean[:,0]).square().mean())
    metrics['group_prediction'].backward()
    assert world.population.rna_to_paired.weight.grad.abs().sum()>0
    train=TrainConfig(steps=1,batch=3,eval_every=1,flow_steps=1)
    pretrain(path,d/'rep.pt',train,world_config=cfg)
    fit_endpoint(d/'endpoint.npz',d/'rep.pt',d/'fit.pt',train)
    predict(d/'fit.pt',d/'query.npz',d/'out.npz',steps=1,draws=2)
    with np.load(d/'out.npz') as out:
        assert out['source_group_aux_prediction'].shape==(2,2) and 'source_paired_prediction' not in out
    for failure,match,changes in [
        ('unverified','require',{'group_aux_source_id':None}),
        ('wrong_window','stratum',{'group_aux_stratum':data['source_stratum'][::-1]}),
        ('leak','overlaps',{'group_aux_source_id':np.repeat('same_assay',n)}),
        ('cell_level','group_aux',{'group_aux_x':np.repeat(data['group_aux_x'][:,None],2,axis=1)})]:
        arr={**data,**changes}
        np.savez(d/(failure+'.npz'),**{k:v for k,v in arr.items() if v is not None})
        with pytest.raises(ValueError,match=match):
            Archive(d/(failure+'.npz'),'static')
