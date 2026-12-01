import numpy as np
import torch
import pytest
from src.world import WorldConfig,LatentWorld
from src.world.relations import spatial_weights,module_values,cross_moment_error
from src.world.relations import ObservedSpatialGraph, edge_cross_covariance
from src.world.objectives import representation_loss
from src.world.data import Archive,GeneStats
from src.world.training import StaticSampler,file_hash
from validation.synthetic import make


def test_no_rewire_hidden_senders_and_no_self():
    coords=torch.tensor([[[0.,0.],[1.,0.],[2.,0.],[5.,0.]]]); v=torch.ones(1,4,dtype=torch.bool)
    a=spatial_weights(coords,v,1); visible=v.clone(); visible[:,1]=False
    b=spatial_weights(coords,v,1,visible=visible)
    assert a[0,0,1]==1 and b[0,0].sum()==0
    assert not a.diagonal(dim1=1,dim2=2).any()
    assert not b[:,:,1].any()
    assert not (b.bool()&~a.bool()).any()


def test_hidden_gradient_and_geometry_invariance():
    torch.manual_seed(1); m=LatentWorld(WorldConfig.small(12)); r=m.population.relations
    z=torch.randn(1,6,m.config.latent,requires_grad=True); v=torch.ones(1,6,dtype=torch.bool); vis=v.clone(); vis[:,1:3]=False
    coords=torch.tensor([[[0.,0.],[1.,0.],[2.,0.],[4.,0.],[5.,1.],[3.,3.]]]); p,mod,w,has=r.masked(z,v,coords,vis)
    (p[:,1:3].square().sum()+mod[:,1:3].square().sum()).backward()
    assert z.grad[:,1:3].abs().sum()==0 and z.grad[:,vis[0]].abs().sum()>0
    shifted=coords@torch.tensor([[0.,-1.],[1.,0.]])+40
    q,_,w2,_=r.masked(z.detach(),v,shifted,vis)
    torch.testing.assert_close(w,w2); torch.testing.assert_close(p.detach(),q)


def test_no_graph_exact_zero_and_mixed_batch():
    torch.manual_seed(2); m=LatentWorld(WorldConfig.small(12)).eval(); z=torch.randn(2,6,m.config.latent); v=torch.ones(2,6,dtype=torch.bool)
    cv=v.clone(); cv[1]=False; coords=torch.randn(2,6,2); coords[1]=float('nan')
    h,w,has=m.population.relations(z,v,coords,cv); assert not h[1].any() and not w[1].any() and not has[1].any()
    a,_=m.population(z,v,coords=coords,coord_valid=cv); b,_=m.population(z[1:],v[1:]); torch.testing.assert_close(a[1:],b,atol=1e-6,rtol=1e-5)


def test_fixed_modules_mask_and_cross_moment():
    x=torch.tensor([[[1.,3.,float('nan'),8.],[3.,5.,7.,9.],[5.,7.,9.,11.]]]); obs=x.isfinite()
    index=torch.tensor([[0,1],[2,3]]); exists=torch.ones_like(index,dtype=torch.bool)
    val,mask=module_values(x,obs,index,exists); assert val[0,0,1]==8 and mask.all()
    vis=torch.tensor([[True,True,False]]); hidden=~vis; w=torch.zeros(1,3,3); w[0,2,0]=1
    assert cross_moment_error(val,val,mask,vis,hidden,w)==0
    pred=val.clone(); pred[0,2]+=2; assert cross_moment_error(pred,val,mask,vis,hidden,w)>0
    assert cross_moment_error(pred,val,mask,vis,hidden,w*0)==0


def test_relation_loss_backward_and_no_spatial_loss():
    torch.manual_seed(3); m=LatentWorld(WorldConfig.small(12)); v=torch.ones(2,12,dtype=torch.bool); x=torch.randn(2,12,12); o=torch.ones_like(x,dtype=torch.bool); cv=v.clone(); cv[1]=False
    src=dict(x=x,observed=o,valid=v,coords=torch.randn(2,12,2),coord_valid=cv)
    l,parts=representation_loss(m,src,mask_rate=.5); l.backward()
    assert parts['spatial_cells']>0 and torch.isfinite(l)
    assert m.population.relations.to_modules.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in m.teacher.parameters())
    _,p=representation_loss(m,{k:v for k,v in src.items() if k not in ('coords','coord_valid')}); assert p['module']==p['relation']==p['spatial']==0


def test_mmap_and_mixed_spatial_archive(tmp_path):
    make(tmp_path); folder=tmp_path/'arrays'; folder.mkdir()
    with np.load(tmp_path/'static.npz',allow_pickle=False) as f: data={k:f[k] for k in f.files}
    cv=data['source_valid'].copy(); cv[::2]=False; data['coord_valid']=cv; data['coords'][~cv]=np.nan
    for k,v in data.items(): np.save(folder/(k+'.npy'),v,allow_pickle=False)
    a=Archive(folder,'static'); assert isinstance(a.data['source_x'],np.memmap); assert a.data['source_observed'].ndim==2
    s=GeneStats.fit(a); b=a.batch([0,1],s,'cpu',18)['source']; assert b['coord_valid'].sum(1).tolist()==[0,18]
    assert StaticSampler(a,.5).sample(4,np.random.default_rng(1)).shape==(4,)
    with pytest.raises(ValueError,match='coherent spatial patches'): a.batch([1],s,'cpu',8)
    assert a.batch([0],s,'cpu',8)['source']['x'].shape[1]==8
    # Release the read-only mapping before rewriting its backing file on Windows.
    del a
    before=file_hash(folder); data['coords'][1,0,0]+=1; np.save(folder/'coords.npy',data['coords']); assert before!=file_hash(folder)


def test_paired_encoder_training_requires_observation():
    torch.manual_seed(13); m=LatentWorld(WorldConfig.small(12,paired_dim=3)); v=torch.ones(1,5,dtype=torch.bool); x=torch.randn(1,5,12); mask=torch.ones(1,5,3,dtype=torch.bool)
    src=dict(x=x,observed=torch.ones_like(x,dtype=torch.bool),valid=v,paired=torch.randn(1,5,3),paired_mask=mask)
    loss,parts=representation_loss(m,src); loss.backward(); assert parts['paired']>0
    assert m.population.paired_readout.weight.grad.abs().sum()>0
    _,parts=representation_loss(m,{**src,'paired_mask':~mask,'paired':torch.full_like(src['paired'],float('nan'))}); assert parts['paired']==0


def test_spatial_cross_moment_uses_physical_sections_and_order():
    cells = ('a', 'b', 'c')
    sections = ('first', 'first', 'second')
    adjacency = [[0., 2., 0.], [1., 0., 0.], [0., 0., 0.]]
    graph = ObservedSpatialGraph(adjacency, cells, sections, 'um', 'observed')
    values = [[1.], [3.], [100.]]
    np.testing.assert_allclose(edge_cross_covariance(values, graph, cell_ids=cells), [[-1.]])
    with pytest.raises(ValueError, match='cell order'):
        edge_cross_covariance(values, graph, cell_ids=cells[::-1])
    adjacency[0][2] = 1.
    with pytest.raises(ValueError, match='physical section'):
        ObservedSpatialGraph(adjacency, cells, sections, 'um', 'observed')
