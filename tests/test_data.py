import numpy as np
import pytest
from src.world.data import Archive,GeneStats,audit_transfer
from validation.synthetic import make

@pytest.fixture
def files(tmp_path): return make(tmp_path)

def mutate(path,output,fn):
    with np.load(path,allow_pickle=False) as f: d={k:f[k] for k in f.files}
    fn(d); np.savez_compressed(output,**d); return output

def test_npz_contract(files):
    a=Archive(files/'endpoint.npz','endpoint'); s=Archive(files/'static.npz','static'); q=Archive(files/'query.npz','query'); audit_transfer(s,a); assert q.schema()==a.schema(); assert a.data['target_x'].shape[1]!=a.cells

def test_query_refuses_future(files):
    f=mutate(files/'query.npz',files/'bad.npz',lambda d:d.update(target_x=np.ones((2,1,24))))
    with pytest.raises(ValueError,match='unexpected query'): Archive(f,'query')

def test_source_group_leakage(files):
    def change(d): d['source_id'][-1]=d['source_id'][0]
    f=mutate(files/'endpoint.npz',files/'bad.npz',change)
    with pytest.raises(ValueError,match='overlaps'): Archive(f,'endpoint')

def test_identical_descriptor_alias(files):
    def change(d): d['action_structure_x'][-1]=d['action_structure_x'][0]
    f=mutate(files/'endpoint.npz',files/'bad.npz',change)
    with pytest.raises(ValueError,match='alias'): Archive(f,'endpoint')

def test_train_only_normalizer(files):
    a=Archive(files/'static.npz','static'); s=GeneStats.fit(a)
    def change(d): d['source_x'][d['split']=='test']+=1000
    f=mutate(files/'static.npz',files/'bad.npz',change); t=GeneStats.fit(Archive(f,'static')); np.testing.assert_allclose(s.mean,t.mean); np.testing.assert_allclose(s.std,t.std)

def test_panel_mismatch(files):
    def change(d): d['target_observed'][0,0]=False
    f=mutate(files/'endpoint.npz',files/'bad.npz',change)
    with pytest.raises(ValueError,match='matched measured gene panel'): Archive(f,'endpoint')

def test_static_overlap(files):
    endpoint=Archive(files/'endpoint.npz','endpoint'); test=endpoint.groups[endpoint.splits=='test'][0]
    def change(d): d['group_id']=d['group_id'].astype('U64'); d['group_id'][0]=test
    f=mutate(files/'static.npz',files/'bad.npz',change)
    with pytest.raises(ValueError,match='overlaps'): audit_transfer(Archive(f,'static'),endpoint)
