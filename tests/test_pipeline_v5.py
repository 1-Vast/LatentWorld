"""Integration regressions for actual training, persistence and task composition."""
from dataclasses import replace
import json
import numpy as np
import pytest
import torch
from src import __version__
from validation.synthetic import make
from src.world import LatentWorld,WorldConfig
from src.world.data import Archive
from src.world.training import TrainConfig,pretrain,fit_endpoint,load_experiment,read,save,FORMAT
from src.world.objectives import representation_loss
from src.tasks.rna_prediction import predict,predict_spatial
from src.tasks.drug_screening import screen,_rank_groups


@pytest.fixture(scope='module')
def experiment(tmp_path_factory):
    p=make(tmp_path_factory.mktemp('pipeline'),71)
    c=TrainConfig(steps=2,batch=3,cap=24,eval_every=1,flow_steps=2,lr=.001)
    pretrain(p/'static.npz',p/'repr.pt',c,small=True)
    fit_endpoint(p/'endpoint.npz',p/'repr.pt',p/'fit.pt',c)
    return p,c


def test_restricted_checkpoint_roundtrip(tmp_path):
    p=tmp_path/'safe.pt'
    save(p,{'format':FORMAT,'population_ids':[np.str_('sample')],'count':np.int64(5),'tensor':torch.ones(2)})
    r=read(p)
    assert r['format']=='lcwm.world.v5' and r['software_version']==__version__
    assert r['population_ids']==['sample'] and type(r['population_ids'][0]) is str
    assert r['count']==5


def test_release_keeps_existing_world_weights_and_rejects_historical_v4(experiment,tmp_path):
    p,_=experiment
    payload=read(p/'fit.pt')
    del payload['software_version']
    legacy=tmp_path/'legacy.pt'
    torch.save(payload,legacy)
    model,info,_=load_experiment(legacy)
    assert 'software_version' not in info
    torch.testing.assert_close(model.world.state_dict(),payload['world_state'])
    torch.save({**payload,'format':'lcwm.relational.v2','software_version':__version__},legacy)
    with pytest.raises(ValueError,match='lcwm.relational.v2'):
        load_experiment(legacy)


def test_real_train_load_predict_screen(experiment):
    p,c=experiment
    info=predict(p/'fit.pt',p/'query.npz',p/'predict.npz',draws=8,steps=2)
    assert info['data_status']=='synthetic'
    with np.load(p/'predict.npz') as f:
        assert f['expression'].shape==(2,8,24) and (f['expression']>=0).all()
    goal={'mode':'signed_effect','weights':{'g00':1.,'g01':-1.}}
    result=screen([p/'fit.pt'],p/'query.npz',goal,p/'screen.json',draws=8,steps=2,repeats=2)
    assert len(result['records'])==2 and all(r['ensemble_std'] is None for r in result['records'])
    assert json.loads((p/'screen.json').read_text())['model_status']==['synthetic']


def test_centered_samples_and_null_reference(experiment):
    p,_=experiment; model,payload,stats=load_experiment(p/'fit.pt'); model.eval()
    a=Archive(p/'query.npz','query'); batch=a.batch([0],stats,'cpu')
    condition={**batch['condition'],'active':torch.zeros(1,dtype=torch.bool),'intensity':torch.zeros(1)}
    out=model(batch['source'],condition,n=9,steps=2)
    torch.testing.assert_close(out['latent'].mean(1),out['anchor'],atol=2e-6,rtol=2e-6)
    assert out['effect_self'].count_nonzero()==0 and out['effect_neighbor'].count_nonzero()==0
    one=model(batch['source'],condition,n=1,steps=2)
    torch.testing.assert_close(one['latent'][:,0],one['anchor'])


def test_pretreatment_requires_real_control_rows(experiment):
    p,c=experiment
    with np.load(p/'endpoint.npz') as f: data={k:f[k] for k in f.files}
    data['source_kind']=np.array('pretreatment'); np.savez(p/'no_control.npz',**data)
    with pytest.raises(ValueError,match='untreated endpoint'):
        fit_endpoint(p/'no_control.npz',p/'repr.pt',p/'invalid.pt',c)


def test_program_coordinates_not_restandardized(experiment):
    p,_=experiment; payload=read(p/'repr.pt'); k=payload['world_config']['groups']
    assert payload['world_state']['latent_mean'][:k].count_nonzero()==0
    torch.testing.assert_close(payload['world_state']['latent_std'][:k],torch.ones(k))


def test_paired_fusion_receives_static_training_gradient():
    torch.manual_seed(5); c=WorldConfig.small(12,groups=6,paired_dim=3)
    model=LatentWorld(c)
    x=torch.randn(2,5,12); valid=torch.ones(2,5,dtype=torch.bool)
    source={'x':x,'observed':torch.ones_like(x,dtype=torch.bool),'valid':valid,
            'paired':torch.randn(2,5,3),'paired_mask':torch.ones(2,5,3,dtype=torch.bool)}
    loss,parts=representation_loss(model,source); loss.backward()
    gradient=model.population.modalities.attn.in_proj_weight.grad
    assert gradient is not None and gradient.abs().sum()>0
    assert torch.isfinite(parts['paired'])
    target_gradient=torch.autograd.grad(
        representation_loss(model,source)[1]['paired'], model.encoder.cls,allow_unused=True)
    assert target_gradient==(None,)


def test_spatial_calibration_is_unpaired_and_explicit(experiment):
    p,c=experiment
    with np.load(p/'endpoint.npz') as f: data={k:f[k] for k in f.files}
    rng=np.random.default_rng(12)
    data['coords']=rng.normal(size=(*data['source_valid'].shape,2)).astype('f')
    data['coord_valid']=data['source_valid'].copy()
    data['target_coords']=rng.normal(size=(*data['target_valid'].shape,2)).astype('f')
    data['target_coord_valid']=data['target_valid'].copy();data['coordinate_unit']=np.array('abstract')
    np.savez(p/'spatial.npz',**data)
    fit_endpoint(p/'spatial.npz',p/'repr.pt',p/'spatial.pt',replace(c,steps=1,spatial_endpoint_weight=.05))
    model,info,stats=load_experiment(p/'spatial.pt')
    assert bool(model.world.spatial_endpoint_fitted)
    assert data['source_x'].shape[1]!=data['target_x'].shape[1]
    archive=Archive(p/'spatial.npz','endpoint');batch=archive.batch([0],stats,'cpu',24)
    out=model.world.imagine_spatial(batch['source'],model.action(batch['condition']),model.reference(batch['condition']))
    assert out['expression'].shape[1]==data['source_x'].shape[1]
    assert not out['experimental']


def test_spatial_ablation_cannot_keep_real_supervision():
    with pytest.raises(ValueError,match='spatial_mode=real'):
        TrainConfig(spatial_mode='off',spatial_endpoint_weight=1.)
