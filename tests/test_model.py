import numpy as np
import torch
import pytest
from src.world import WorldConfig,LatentWorld
from src.world.action import ActionConfig,ConditionedExperiment
from src.world.action import ActionFeatures
from src.world.objectives import representation_loss,endpoint_loss
from src.tasks.rna_evaluation import energy

@pytest.fixture
def example():
    torch.set_num_threads(2); torch.manual_seed(12)
    # Each endpoint program retains measured support despite missing gene 2.
    c=WorldConfig.small(12,groups=6,context_dim=2,paired_dim=3); w=LatentWorld(c); m=ConditionedExperiment(w,ActionConfig({'structure':4,'annotation':2},dim=c.action_dim))
    v=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    x=torch.randn(2,5,12); o=v[...,None].expand_as(x).clone(); o[:,:,2]=False; x[~o]=float('nan')
    s=dict(x=x,valid=v,observed=o,coords=torch.randn(2,5,2),context=torch.randn(2,2),context_mask=torch.ones(2,2,dtype=torch.bool),paired=torch.randn(2,5,3),paired_mask=v[...,None].expand(2,5,3).clone())
    cond=dict(features={'structure':torch.randn(2,4),'annotation':torch.randn(2,2)},masks={'structure':torch.ones(2,4,dtype=torch.bool),'annotation':torch.zeros(2,2,dtype=torch.bool)},intensity=torch.tensor([.2,.9]),active=torch.ones(2,dtype=torch.bool))
    y=torch.randn(2,7,12); t=dict(x=y,valid=torch.ones(2,7,dtype=torch.bool),observed=torch.ones_like(y,dtype=torch.bool)); t['observed'][:,:,2]=False; t['x'][~t['observed']]=0
    # Archive normally cleans values before objectives.
    s['x']=s['x'].masked_fill(~s['observed'],0)
    return m,s,cond,t

def test_shape_and_cell_permutation(example):
    m,s,a,t=example; m.eval(); noise=torch.randn(2,9,m.world.config.latent)
    p=m(s,a,n=9,steps=2,noise=noise)['expression']; ids=torch.tensor([3,0,4,2,1]); ss={k:(x[:,ids] if k in ('x','observed','valid','coords','paired','paired_mask') else x) for k,x in s.items()}
    q=m(ss,a,n=9,steps=2,noise=noise)['expression']; assert p.shape==(2,9,12); torch.testing.assert_close(p,q,atol=3e-6,rtol=3e-5)

def test_population_state_uses_only_valid_cells_in_fixed_coordinates(example):
    m, source, _, _ = example
    with pytest.raises(RuntimeError, match='eval-mode'):
        m.world.population_state(source)
    m.eval()
    m.world.latent_mean.fill_(1.)
    m.world.latent_std.fill_(2.)
    encoded = m.world.normalize(m.world.encode(source))
    expected = torch.stack([z[valid].mean(0) for z, valid in zip(encoded, source['valid'])])
    actual = m.world.population_state(source)
    assert not actual.requires_grad
    torch.testing.assert_close(actual, expected)

def test_missing_values_and_modalities(example):
    m,s,a,t=example; m.eval(); noise=torch.randn(2,6,m.world.config.latent)
    p=m(s,a,n=6,steps=2,noise=noise)['expression']; ss={**s,'x':s['x'].masked_fill(~s['observed'],float('nan')),'paired':s['paired'].masked_fill(~s['paired_mask'],float('nan'))}
    aa={**a,'features':{**a['features'],'annotation':torch.full_like(a['features']['annotation'],float('nan'))}}
    q=m(ss,aa,n=6,steps=2,noise=noise)['expression']; torch.testing.assert_close(p,q)

def test_inactive_descriptor_invariance(example):
    m,s,a,t=example; m.eval(); a={**a,'active':torch.zeros_like(a['active']),'intensity':torch.zeros_like(a['intensity'])}; b={**a,'features':{k:torch.randn_like(v)*100 for k,v in a['features'].items()}}
    torch.testing.assert_close(m.action(a),m.action(b)); assert not hasattr(m.action_encoder,'state_adapter')

def test_active_condition_is_connected(example):
    m,s,a,t=example; a={**a,'features':{**a['features'],'structure':a['features']['structure'].clone().requires_grad_(True)}}
    m.world.calibrated.fill_(True); m.world.freeze_representation(); loss,_=endpoint_loss(m.world,s,t,m.action(a)); loss.backward()
    assert a['features']['structure'].grad.abs().sum()>0
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.world.flow.parameters())
    assert all(p.grad is None for p in m.world.encoder.parameters()); assert all(p.grad is None for p in m.world.decoder.parameters())

def test_static_masked_prediction(example):
    m,s,a,t=example
    loss,parts=representation_loss(m.world,s,mask_rate=.5)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in parts.values())
    assert parts['denoise']>0 and 'jepa' not in parts
    assert any(p.grad is not None for p in m.world.encoder.parameters())
    assert not any(k.startswith(('teacher.', 'mask_predictor.')) for k in m.world.state_dict())


def test_legacy_teacher_checkpoint_loads_strictly_inside_experiment(example):
    model,source,_,_=example
    model.eval()
    with torch.no_grad():
        expected=model.world.encode(source)
    legacy=model.state_dict()
    for key,value in model.world.encoder.state_dict().items():
        legacy['world.teacher.'+key]=torch.zeros_like(value)
    width=model.world.config.width
    for index in (0,2):
        legacy[f'world.mask_predictor.{index}.weight']=torch.zeros(width,width)
        legacy[f'world.mask_predictor.{index}.bias']=torch.zeros(width)
    model.load_state_dict(legacy,strict=True)
    with torch.no_grad():
        torch.testing.assert_close(model.world.encode(source),expected,rtol=0,atol=0)
    del legacy['world.encoder.cls']
    legacy['world.encoder.typo']=torch.tensor(0.)
    with pytest.raises(RuntimeError) as error:
        model.load_state_dict(legacy,strict=True)
    assert 'world.encoder.cls' in str(error.value) and 'world.encoder.typo' in str(error.value)

def test_energy_permutation_and_unequal_count(example):
    _,s,_,t=example; x=s['x'][0,:3]; y=t['x'][0]; torch.testing.assert_close(energy(x,y),energy(x.flip(0),y.flip(0)))

def test_hidden_spatial_expression_cannot_enter_prediction(example):
    m,s,a,t=example; m.eval(); z=m.world.encode(s); visible=s['valid'].clone(); visible[:,1]=False; alt=z.clone(); alt[:,1]=1000
    x=m.world.population.masked_spatial(z,visible,s['valid'],s['coords']); y=m.world.population.masked_spatial(alt,visible,s['valid'],s['coords']); torch.testing.assert_close(x,y)


def test_action_reference_checks_coordinates_and_missing_values():
    action = ActionFeatures([2., 3.], ('a', 'b'), [True, True], 'schema_v1', 'active')
    reference = ActionFeatures([1., 3.], ('a', 'b'), [True, True], 'schema_v1', 'reference')
    np.testing.assert_array_equal(action.contrast(reference), [1., 0.])
    np.testing.assert_array_equal(reference.contrast(reference), [0., 0.])
    incomplete = ActionFeatures([1., np.nan], ('a', 'b'), [True, False], 'schema_v1', 'reference')
    with pytest.raises(ValueError, match='unknown'):
        action.contrast(incomplete)
    reversed_order = ActionFeatures([3., 1.], ('b', 'a'), [True, True], 'schema_v1', 'reference')
    with pytest.raises(ValueError, match='coordinates'):
        action.contrast(reversed_order)
