from copy import deepcopy

import numpy as np
import pytest
import torch

from src.drug import ActionConfig, ConditionedExperiment
from src.world import LatentWorld, WorldConfig
from src.world.data import Archive, GeneStats
from src.world.training import FORMAT, endpoint_partitions, file_hash
from src.world.trajectory import audit_calibration
from src.world.trajectory_evaluation import _audit, evaluate_rollout


def archive_data():
    rows = []
    rng = np.random.default_rng(4)
    for role in ("train", "val", "test"):
        for origin in range(2):
            group = f"{role}-{origin}"
            start = rng.normal(size=(4,8)).astype("f")
            middle = start+.35
            for branch,move in (("continue",.6),("withdraw",-.25)):
                path = group+"/"+branch
                rows.extend([(role,group,path,0,group,group+"-mid","apply",start,middle),
                             (role,group,path,1,group+"-mid",path+"-end",branch,middle,middle+move)])
    role,group,path,index,source,target,label,x,y = zip(*rows)
    n = len(rows)
    active = np.array([key!="withdraw" for key in label])
    return dict(feature_names=np.array(list("abcdefgh")), expression_unit=np.array("log1p_normalized"),
                source_x=np.stack(x), target_x=np.stack(y), source_valid=np.ones((n,4),bool),
                target_valid=np.ones((n,4),bool),source_observed=np.ones((n,8),bool),
                target_observed=np.ones((n,8),bool), split=np.array(role), group_id=np.array(group),
                trajectory_id=np.array(path), step_index=np.array(index), source_id=np.array(source),target_id=np.array(target),
                source_kind=np.array("pretreatment"), endpoint_label=np.array("assay"),protocol=np.array("group"),
                event=np.array([{"apply":1,"continue":2,"withdraw":3}[key] for key in label]),elapsed_hours=np.full(n,12.,"f"),
                action_version=np.array("v1"), family_id=np.full(n,"f"), background_id=np.full(n,"b"),condition_id=np.array(label),
                active=active,intensity=active.astype("f"),action_structure_x=np.ones((n,1),"f"),
                action_structure_mask=active[:,None],action_structure_names=np.array(["value"]))


def test_cross_stage_roles_and_legacy_calibration(tmp_path):
    pack = archive_data()
    roles = pack["split"]
    pack.update(protocol=np.array("joint"), condition_id=roles, family_id=roles, background_id=roles,
                control_id=np.char.add("vehicle-",pack["group_id"]))
    for side in ("source","target"):
        pack[side+"_donor_id"] = pack[side+"_section_id"] = pack["group_id"]
        pack[side+"_sample_id"] = pack[side+"_id"]
        pack[side+"_dataset_id"] = np.full(len(roles),"study")
    for i,role in enumerate(("train","val","test"),1):
        pack["action_structure_x"][roles==role] = float(i)
    data = tmp_path/"calibration.npz"
    np.savez(data,**pack)
    archive = Archive(data,"endpoint")
    ids = endpoint_partitions(archive)
    assert "study::vehicle-val-0" in ids["val"]["sample_id"]
    parent = dict(archive_hash="single-drug-archive", protocol=archive.protocol, endpoint_partitions=ids)
    reg, protocols, legacy = audit_calibration(parent,archive,data,ids)
    assert reg==ids and legacy=={} and protocols==["joint"]
    cp = dict(parent, archive_hash=file_hash(data), schema=archive.schema(), partition_protocols=protocols,
              train_groups=ids["train"]["group"],val_groups=ids["val"]["group"],
              endpoint_used_populations=ids["train"]["population"]+ids["val"]["population"])
    for split in ("val","test"):
        _audit(cp,archive,data,split)
    for key in ids["val"]:
        changed = deepcopy(ids)
        changed["train"][key].append(ids["val"][key][0])
        with pytest.raises(ValueError,match=key+" overlaps parent train and current val"):
            audit_calibration(dict(parent,endpoint_partitions=changed),archive,data,ids)
    # A blind condition must also retain its role when later stages are fitted.
    changed = deepcopy(ids)
    changed["test"]["condition"].append(ids["train"]["condition"][0])
    with pytest.raises(ValueError,match="condition overlaps parent test and current train"):
        audit_calibration(dict(parent,endpoint_partitions=changed),archive,data,ids)
    del parent["endpoint_partitions"]
    with pytest.raises(ValueError,match="exact endpoint partitions"):
        audit_calibration(parent,archive,data,ids)
    parent["archive_hash"] = file_hash(data)
    assert audit_calibration(parent,archive,data,ids)[0]==ids
    # A group-only older model can transfer with disjoint identifiable data.
    pack["protocol"] = np.array("group")
    np.savez(data,**pack)
    archive = Archive(data,"endpoint")
    old = dict(archive_hash="earlier",protocol="group",physical_identity_registry={"source_donor_id":["other::X"]})
    merged,_,uncertain = audit_calibration(old,archive,data,ids)
    assert uncertain["donor_id"]==["other::X"]
    old.update(endpoint_partitions=merged,legacy_unassigned_partitions=uncertain)
    ids["val"]["donor_id"].append("other::X")
    with pytest.raises(ValueError,match="without its original split"):
        audit_calibration(old,archive,data,ids)


def test_rollout_scoring_respects_future_isolation_and_comparability(tmp_path):
    torch.manual_seed(4)
    torch.set_num_threads(1)
    pack = archive_data()
    data = tmp_path/"edges.npz"
    np.savez(data,**pack)
    a = Archive(data,"endpoint")
    wc = WorldConfig.small(8,width=16,heads=2,groups=4,latent=8,action_dim=4,paired_dim=2)
    ac = ActionConfig({"structure":1},dim=4)
    model = ConditionedExperiment(LatentWorld(wc),ac,"pretreatment")
    cp = dict(format=FORMAT,stage="endpoint",schema={**a.schema(),"paired_names":["M1","M2"]},stats=GeneStats.fit(a).state(),archive_hash=file_hash(data),
              world_config=wc.to_dict(),action_config=ac.to_dict(),world_state=model.world.state_dict(),
              action_state=model.action_encoder.state_dict(),gene_groups=model.world.encoder.gene_groups.tolist())
    checkpoint = tmp_path/"endpoint.pt"
    torch.save(cp,checkpoint)
    result = evaluate_rollout(checkpoint,data)
    by = result["horizons"]["2"]
    assert by["scores"]["swap"]["paths"] == 4 and by["scores"]["direct"]["groups"]==2
    assert by["branches"]["pairs"] == 2 and by["branches"]["zero"] > 0
    assert result["horizons"]["1"]["scores"]["swap"]["group_macro_rmse"] is None
    # Perturb only measured test middle populations. An oracle restart sees
    # the alteration, open and direct forecasts at the second endpoint cannot.
    test = pack["split"]=="test"
    pack["target_x"][test & (pack["step_index"]==0)] += .7
    pack["source_x"][test & (pack["step_index"]==1)] += .7
    np.savez(data,**pack)
    with pytest.raises(ValueError,match="original trajectory"):
        evaluate_rollout(checkpoint,data)
    cp["archive_hash"] = file_hash(data)
    torch.save(cp,checkpoint)
    altered = evaluate_rollout(checkpoint,data)["horizons"]["2"]["scores"]
    for name in ("open","direct","swap"):
        assert altered[name]==by["scores"][name]
    assert altered["restart"]!=by["scores"]["restart"]
    # No valid branch comparison when second intervals differ.
    pack["elapsed_hours"][test & (pack["event"]==3)] = 72.
    np.savez(data,**pack)
    cp["archive_hash"] = file_hash(data)
    torch.save(cp,checkpoint)
    assert evaluate_rollout(checkpoint,data)["horizons"]["2"]["branches"]["zero"] is None
    pack["paired_names"] = np.array(["M2","M1"])
    pack["paired_x"] = np.zeros((*pack["source_valid"].shape,2),dtype="f")
    pack["paired_mask"] = np.broadcast_to(pack["source_valid"][...,None],pack["paired_x"].shape)
    np.savez(data,**pack)
    cp["archive_hash"] = file_hash(data)
    torch.save(cp,checkpoint)
    with pytest.raises(ValueError,match="schema"):
        evaluate_rollout(checkpoint,data)
