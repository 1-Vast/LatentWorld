import numpy as np
import pytest
import torch

from src.world import LatentWorld, WorldConfig
from src.world.adapters import _source_times, prepare_archive
from src.world.data import Archive
from src.world.training import TrainConfig, fit_endpoint, pretrain, read
from src.tasks.rna_prediction import predict_rollout
from src.world.trajectory import fit_transition
from validation.synthetic import make


def test_calendar_and_missing_interval_do_not_change_legacy_predictions():
    torch.manual_seed(27)
    world=LatentWorld(WorldConfig.small(8,width=16,heads=2,groups=4,latent=8,action_dim=8)).eval()
    src=dict(x=torch.randn(2,2,8),valid=torch.ones(2,2,dtype=torch.bool),observed=torch.ones(2,2,8,dtype=torch.bool))
    start=world.initial_state(src)
    ref=torch.zeros(2,1,8)
    args=dict(event=torch.zeros(2,dtype=torch.long),elapsed_hours=torch.full((2,),24.))
    old={k:v.clone() for k,v in world.state_dict().items() if k!="transition.drift_source_clock"}
    expected=world.step(start,ref,ref,**args)["z"]
    with torch.no_grad():
        world.transition.drift_source_clock[world.config.width:].fill_(.5)
    known=world.initial_state(dict(src,source_time_hours=torch.tensor([0.,float("nan")])))
    first=world.step(known,ref,ref,**args)
    assert torch.equal(first["z"],expected) and first["source_time_hours"][0]==24
    assert torch.isnan(first["source_time_hours"][1])
    second=world.step(first,ref,ref,**args)
    plain=world.step(start,ref,ref,**args)
    torch.testing.assert_close(second["z"][0],plain["z"][0]+.5*np.log(2))
    assert torch.equal(second["z"][1],plain["z"][1])
    missing=world.step(first,ref,ref,**{**args,"elapsed_hours":None})
    assert "source_time_hours" not in missing
    assert "source_time_hours" not in world.step(missing,ref,ref,**args)
    assert torch.equal(world.step(start,ref,ref,**args)["z"],expected)
    world.load_state_dict(old,strict=True)
    assert not world.transition.drift_source_clock.count_nonzero()
    assert torch.equal(world.step(first,ref,ref,**args)["z"],expected)


def test_manifest_explicit_clock_units():
    t=_source_times({"source_time_unit":"days"},[{"source_time":11},{}])["source_time_hours"]
    assert t[0]==264 and np.isnan(t[1])
    np.testing.assert_equal(t,_source_times({},[{"source_time_hours":264},{}])["source_time_hours"])
    for m,rs in (({},[{"source_time":11}]),({"source_time_unit":"days"},[{"source_time_hours":11}]),
                 ({},[{"source_time_hours":True}])):
        with pytest.raises(ValueError,match="source_time"):
            _source_times(m,rs)


def test_prepare_converts_only_the_original_query_clock(tmp_path):
    ad=pytest.importorskip("anndata")
    x=ad.AnnData(np.ones((3,2),dtype=np.float32))
    x.var["feature"]=["A","B"]
    h5ad=tmp_path/"origin.h5ad"
    x.write_h5ad(h5ad)
    pop=dict(input="s",sample_id="cells",selector={})
    row=dict(source=pop,active=False,trajectory_id="query",event="natural",elapsed_hours=24.)
    manifest=dict(kind="query",observation_unit="cell",species="abstract",feature_names=["A","B"],
                  source_kind="pretreatment",endpoint_label="future",action_version="natural",dose_unit="abstract",
                  source_time_unit="days",rows=[dict(row,step_index=0,source_time=3.),dict(row,step_index=1)],
                  inputs={"s":dict(path=str(h5ad),dataset_id="d",single_sample_id="cells",
                                   gene_id_column="feature",input_unit="raw_counts",full_measured_rna=True,rna_only=True,
                                   all_var_genes_measured=True)})
    path=tmp_path/"query.npz"
    prepare_archive(manifest,path)
    np.testing.assert_equal(Archive(path,"query").data["source_time_hours"],[72.,np.nan])


def test_trained_clock_survives_transfer_and_query_uses_only_origin(tmp_path,monkeypatch):
    make(tmp_path)
    with np.load(tmp_path/"endpoint.npz") as f:
        drug=dict(f)
    rows=np.concatenate([np.flatnonzero(drug["split"]==s)[:2] for s in ("train","val","test")])
    e={k:v[rows].copy() if v.ndim and len(v)==len(drug["split"]) else v for k,v in drug.items()}
    paths=np.repeat(["a","b","c"],2)
    e.update(source_kind=np.array("pretreatment"),group_id=paths,trajectory_id=paths,step_index=np.tile([0,1],3),
             event=np.zeros(6,int),elapsed_hours=np.full(6,12.),source_time_hours=np.tile([24.,36.],3),
             active=np.zeros(6,bool),intensity=np.zeros(6,"f"),condition_id=np.full(6,"natural"),
             background_id=np.full(6,"same"),source_id=np.char.add(paths,np.tile(["0","1"],3)),
             target_id=np.char.add(paths,np.tile(["1","2"],3)))
    e["source_x"][1::2]=e["target_x"][::2,:e["source_x"].shape[1]]
    np.savez(tmp_path/"edges.npz",**e)
    c=TrainConfig(steps=2,eval_every=2,batch=2,cap=24,flow_steps=2,lr=.001,device="cpu")
    pretrain(tmp_path/"static.npz",tmp_path/"rep.pt",c,
             world_config=WorldConfig.small(24,width=16,heads=2,groups=4,latent=8,action_dim=8,context_dim=2))
    fit_transition(tmp_path/"edges.npz",tmp_path/"rep.pt",tmp_path/"base.pt",c)
    base=read(tmp_path/"base.pt")
    clock="transition.drift_source_clock"
    assert torch.count_nonzero(base["world_state"][clock]) and "drift_source_clock" in base["base_initial_state"]
    # No recorded onset in the drug archive: inheritance/freeze keep the
    # trained value, reset restores exactly the pretraining initialization.
    for transfer in ("inherit","freeze","reset"):
        fit_endpoint(tmp_path/"endpoint.npz",tmp_path/"base.pt",tmp_path/"drug.pt",c,transfer=transfer)
        target=base["base_initial_state"]["drift_source_clock"] if transfer=="reset" else base["world_state"][clock]
        assert torch.equal(read(tmp_path/"drug.pt")["world_state"][clock],target)
    q={k:v for k,v in e.items() if k not in ("split","group_id","protocol") and not k.startswith("target_")}
    for k,v in q.items():
        if v.ndim and len(v)==6:
            q[k]=v[:2].copy()
            if k.startswith(("source_","context_")):
                q[k][1]=q[k][0]
    q["source_time_hours"][1]=np.nan
    qpath=tmp_path/"q.npz"
    np.savez(qpath,**q)
    batch=Archive.batch
    def origin_only(self,rows,*args,**kwargs):
        assert self.data["step_index"][rows].tolist()==[0]
        return batch(self,rows,*args,**kwargs)
    monkeypatch.setattr(Archive,"batch",origin_only)
    predict_rollout(tmp_path/"base.pt",qpath,tmp_path/"result.npz")
    with np.load(tmp_path/"result.npz") as f:
        np.testing.assert_array_equal(f["predicted_time_hours"],[36,48])
    q["source_time_hours"][1]=36.
    np.savez(qpath,**q)
    with pytest.raises(ValueError,match="only its original"):
        Archive(qpath,"query")
    e["source_time_hours"]=np.tile([24.,np.nan],3)
    e["source_time_hours"][2:4]=[np.nan,36.]
    np.savez(tmp_path/"sparse.npz",**e)
    filled=Archive(tmp_path/"sparse.npz","endpoint").data["source_time_hours"]
    np.testing.assert_equal(filled,[24.,36.,np.nan,36.,24.,36.])
    e["source_time_hours"][1]=99.
    np.savez(tmp_path/"bad.npz",**e)
    with pytest.raises(ValueError,match="inconsistent"):
        Archive(tmp_path/"bad.npz","endpoint")
