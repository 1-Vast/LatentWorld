from copy import deepcopy

import numpy as np
import pytest
import torch

from src.world.action import ActionConfig, ConditionedExperiment
from src.world import LatentWorld, WorldConfig
from src.world.data import Archive, GeneStats
from src.world.training import FORMAT, endpoint_partitions, file_hash
from src.world.trajectory import audit_calibration
from src.tasks.rna_trajectory_evaluation import _audit, _branch_scores, _geometric_median, _population_interaction, evaluate_rollout
from src.tasks.rna_trajectory_evaluation import _rotate_latent_increment


def test_increment_rotation_preserves_mean_mask_and_clock():
    valid = torch.tensor([[True, False, True, True], [True, False, False, False]])
    start = torch.tensor([[[1.], [0.], [3.], [5.]], [[2.], [0.], [0.], [0.]]])
    end = torch.tensor([[[2.], [0.], [5.], [9.]], [[4.], [0.], [0.], [0.]]])
    clock = torch.tensor([4., 4.])
    state = dict(z=end, valid=valid, source_time_hours=clock)
    rotated = _rotate_latent_increment(dict(z=start), state)
    torch.testing.assert_close(rotated["z"][:, :, 0], torch.tensor([[5., 0., 4., 7.], [4., 0., 0., 0.]]))
    torch.testing.assert_close(rotated["z"].sum(1), end.sum(1))
    assert rotated["valid"] is valid and rotated["source_time_hours"] is clock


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
    n = len(pack["group_id"])
    pack.update(context_x=np.tile(np.array([1.,0.],"f"),(n,1)),
                context_mask=np.tile([True,False],(n,1)),context_names=np.array(["medium","unrecorded"]))
    data = tmp_path/"edges.npz"
    np.savez(data,**pack)
    a = Archive(data,"endpoint")
    wc = WorldConfig.small(8,width=16,heads=2,groups=4,latent=8,action_dim=4,paired_dim=2,context_dim=2)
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
    residual = by["branches"]["residual"]
    for method in ("open","direct","predicted_state_swap","measured_restart"):
        comparison = residual["comparisons"][method]
        assert comparison["groups"] == comparison["pairs"] == 2
        assert comparison["open_rmse"] == pytest.approx(by["branches"]["open"])
        assert comparison["train_mean_rmse"] < 1e-6
    assert [(r["training_groups"],r["swap_groups"]) for r in residual["rows"]] == [(2,1),(2,1)]
    final = by["branches"]["last_action_after_shared_prefix"]
    interaction = final["population_interaction"]
    assert interaction == by["branches"]["population_interaction"]
    assert interaction["groups"] == 2 and interaction["group_pair_protocols"] == 1
    assert final["comparisons"] == residual["comparisons"]
    reference = final["controls"]["train_geometric_median"]
    assert reference["groups"] == 2 and reference["method_rmse"] < 1e-6
    assert reference["open_rmse"] == pytest.approx(by["branches"]["open"])
    assert all(r["geometric_median_training_groups"]==2 for r in residual["rows"])
    assert final["pairs"] == final["shared_recorded_prestep_pairs"] == final["groups"] == 2
    rotation = by["within_population_increment_rotation"]
    assert rotation["endpoint"]["groups"] == rotation["shared_prefix_branch"]["groups"] == 2
    assert sum(r["observations"] for r in rotation["endpoint"]["by_group"]) == 4
    assert all(r["direct_matched_observations"] == 1 for r in rotation["shared_prefix_branch"]["by_group"])
    protocol, = rotation["by_protocol"]
    assert protocol["groups"] == 2 and len(protocol["elapsed_hours"]) == 2
    assert "within_population_increment_rotation" not in result["horizons"]["1"]
    assert all(r["shared_prefix_steps"] == 1 for r in residual["rows"])
    assert result["horizons"]["1"]["scores"]["swap"]["group_macro_rmse"] is None
    # Each copy of a source may use a different legal fill value for a missing
    # context. Branch origins, cross-group matches and restart donors are unchanged.
    pack["context_x"][:,1] = np.arange(n)
    pack["context_x"][::3,1] = np.nan
    np.savez(data,**pack)
    cp["archive_hash"] = file_hash(data)
    torch.save(cp,checkpoint)
    filled = evaluate_rollout(checkpoint,data)["horizons"]["2"]
    assert filled["branches"] == by["branches"]
    assert filled["measured_restart_control"] == by["measured_restart_control"]
    # A measured difference between groups still separates the protocols.
    other_context = pack["group_id"]=="test-1"
    pack["context_x"][other_context,0] = 2.
    np.savez(data,**pack)
    cp["archive_hash"] = file_hash(data)
    torch.save(cp,checkpoint)
    separated = evaluate_rollout(checkpoint,data)["horizons"]["2"]["branches"]
    assert separated["pairs"] == 2 and separated["population_interaction"]["groups"] == 0
    pack["context_x"][other_context,0] = 1.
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
    altered_horizon = evaluate_rollout(checkpoint,data)["horizons"]["2"]
    altered = altered_horizon["scores"]
    for name in ("open","direct","swap"):
        assert altered[name]==by["scores"][name]
    for name in ("open","direct","predicted_state_swap"):
        assert altered_horizon["branches"]["residual"]["comparisons"][name] == residual["comparisons"][name]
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


def test_training_contrast_orientation_replicates_gene_support_and_swap_units():
    def pair(group, origin, measured, mask, reverse=False, clock=0):
        measured = np.array(measured, float)
        arms = []
        for arm in ("A","B"):
            value = measured if arm == "A" else np.zeros_like(measured)
            prediction = np.array([6.,2.,0.]) if arm == "A" else np.zeros_like(measured)
            arms.append(dict(group=group, start_id=origin, start_signature=origin, prestep_id=origin+"mid", target_id=origin+arm,
                             trajectory=origin+arm, durations=(12.,24.), backgrounds=("b","b"),
                             origin_clock=(clock,), context=(clock,), schedule=("first",arm),
                             panel=np.array(mask,bool), truth=value, prediction=prediction))
        return arms[::-1] if reverse else arms

    # Group t1 has two origins, t2 only one. The reference is [5,4,unmeasured].
    train = pair("t1","x",[1,2,0],[1,1,0]) + pair("t1","y",[3,900,0],[1,0,0])
    train += pair("t2","z",[8,6,0],[1,1,0], reverse=True)
    held = pair("u","a",[8,4,999],[1,1,1], reverse=True) + pair("u","b",[6,4,0],[1,1,1])
    held += pair("v","c",[8,4,0],[1,1,1]) + pair("w","d",[8,4,0],[1,1,1])
    held += pair("other-clock","e",[6,4,0],[1,1,1],clock=24) + pair("other-panel","f",[0,0,6],[0,0,1])
    swaps = []

    def exchange(recipient, donor):
        swaps.append((recipient["start_id"],donor["start_id"],donor["schedule"][-1]))
        return donor["prediction"]

    report = _branch_scores(held,train,exchange)["residual"]
    row = report["rows"][0]
    assert row["target_ids"] == ["aA","aB"]
    assert row["measured_genes"] == 3 and row["supported_genes"] == 2
    assert row["training_groups"] == 2 and row["min_training_groups_per_gene"] == 2
    assert row["observed_residual_rms"] == pytest.approx(3/np.sqrt(2))
    assert row["predicted_residual_rms"] == pytest.approx(np.sqrt(2.5))
    assert row["open"] == pytest.approx(2.)
    assert row["swap_groups"] == 2
    assert [s[1:] for s in swaps if s[0]=="a"] == [("c","A"),("c","B"),("d","A"),("d","B")]
    assert [r["status"] for r in report["rows"][-2:]] == ["no_matching_training_contrast","no_shared_training_genes"]
    expected = (((3+1)/2+3+3)/3)/np.sqrt(2)
    assert report["comparisons"]["open"]["train_mean_rmse"] == pytest.approx(expected)
    assert report["comparisons"]["open"]["pairs"] == 4 and report["comparisons"]["open"]["groups"] == 3
    assert report["comparisons"]["direct"]["method_rmse"] is None

    # Both arms still share an origin and durations. An earlier action
    # change disqualifies the pair from a test specific to the last step.
    early = pair("early","g",[8,4,0],[1,1,0])
    early[1]["schedule"] = ("different-first","B")
    separate = pair("late","h",[8,4,0],[1,1,0])
    separate[1]["prestep_id"] = "independent-well"
    mixed = _branch_scores(early+separate,train,exchange)
    assert mixed["pairs"] == 2 and [r["first_differing_step"] for r in mixed["residual"]["rows"]] == [1,2]
    final = mixed["last_action_after_shared_prefix"]
    assert final["pairs"] == final["comparisons"]["open"]["groups"] == 1
    assert final["shared_recorded_prestep_pairs"] == 0
    empty = _branch_scores(early,train,exchange)["last_action_after_shared_prefix"]
    assert empty["pairs"] == 0 and empty["comparisons"]["open"]["method_rmse"] is None

    # A cold schedule can still compare measured restart and predicted swaps.
    cold = pair("u","u",[1,2,0],[1,1,0],clock=48) + pair("v","v",[4,1,0],[1,1,0],clock=48)
    for r in cold:
        r["restart_vector"] = r["prediction"]
    final = _branch_scores(cold,train,exchange)["last_action_after_shared_prefix"]
    for name in ("predicted_state_swap","measured_restart"):
        assert final["controls"][name]["groups"] == 2 and final["controls"][name]["method_minus_open"] == 0
        assert final["comparisons"][name]["groups"] == 0 and final["comparisons"][name]["train_mean_rmse"] is None
    assert final["controls"]["train_geometric_median"]["pairs"] == 0
    assert all(r["train_geometric_median"] is None for r in report["rows"])

    # One group has many divergent measured contrasts. Give that group one
    # total vote, distributed over its pairs. Two incomplete pairs from a
    # fourth group cannot be assembled into a complete measured contrast.
    train = []
    for i,x in enumerate([0]*8+[1000]):
        train.extend(pair("a",f"a{i}",[x,x,0],[1,1,0]))
    train += pair("b","b0",[10,10,0],[1,1,0]) + pair("c","c0",[20,20,0],[1,1,0])
    train += pair("d","d0",[99,0,0],[1,0,0]) + pair("d","d1",[0,99,0],[0,1,0])
    held = pair("e","e0",[10,10,0],[1,1,0]) + pair("f","f0",[3,3,1],[1,1,1])
    scores = _branch_scores(held,train,exchange)
    good,partial = scores["residual"]["rows"]
    assert good["geometric_median_training_groups"]==3 and good["train_geometric_median"]==pytest.approx(0.)
    assert partial["status"]=="scored" and partial["geometric_median_training_groups"]==0
    assert partial["train_geometric_median"] is None
    matched = scores["controls"]["train_geometric_median"]
    assert matched["pairs"]==matched["groups"]==1
    assert matched["open_rmse"]==pytest.approx(np.sqrt(40.))
    assert scores["residual"]["comparisons"]["train_geometric_median"]["open_rmse"] == matched["open_rmse"]


def test_population_interaction_origin_weights_matching_and_shared_panel():
    def branch(group, origin, actual, predicted, panel, ctx="matched", target="arm"):
        left = dict(group=group,start_id=origin,context=ctx,target_id=origin+target,truth=np.array(actual,float),prediction=np.array(predicted,float))
        right = dict(target_id=origin+"ref",truth=np.zeros(3),prediction=np.zeros(3))
        return ("same-schedules",left,right,np.array(panel,bool))

    first = branch("g1","one",[1,500,0],[2,-999,0],[1,1,0])
    second = branch("g1","two",[5,400,0],[8,888,0],[1,1,0])
    other = branch("g2","three",[7,0,0],[6,0,0],[1,0,0])
    separate = branch("g3","four",[30,0,0],[70,0,0],[1,0,0],ctx="other")
    disjoint = branch("g4","five",[0,0,1],[0,0,1],[0,0,1])
    empty = _population_interaction([first,second,separate,disjoint])
    assert empty["groups"] == 0 and empty["open_rmse"] is None
    scores = _population_interaction([first,first,first,second,other,separate,disjoint])
    # Only gene 0 is shared. Group contrasts are (3,7) in truth and (5,6) in prediction.
    assert scores == dict(groups=2,protocols=1,group_pair_protocols=1,open_rmse=3.,zero_interaction_rmse=4.)
    another = branch("g1","one",[5,500,0],[8,-999,0],[1,1,0],target="different-sample")
    assert _population_interaction([first,another,other]) == _population_interaction([first,first,another,other])
    hidden = branch("g2","three",[7,0,np.nan],[6,np.nan,0],[1,0,0])
    assert _population_interaction([first,other]) == _population_interaction([first,hidden])
    for observed, predicted in ((np.nan,1.), (1.,np.inf)):
        invalid = branch("g2","three",[observed,0,0],[predicted,0,0],[1,0,0])
        with pytest.raises(ValueError, match="measured gene"):
            _population_interaction([first,invalid])


def test_geometric_median_coincident_and_extreme_contrasts():
    assert _geometric_median([[2.,3.]], [1.]) == pytest.approx([2.,3.])
    assert _geometric_median([[1.,1.],[1.,1.],[1.e120,0.]], [1.,1.,1.]) == pytest.approx([1.,1.])
    # The initial coordinate median is one of the points. Its subgradient
    # requires an update toward the interior of this right isosceles triangle.
    values = np.array([[0.,0.],[3.,0.],[0.,3.]])
    assert _geometric_median(values, [1.,1.,1.]) == pytest.approx([(3-np.sqrt(3.))/2]*2)
    # The optimum can be an observed point with less than half the weight.
    values = [[-.9003,.4913],[.1681,-.2963],[-.2928,-.3068],[.0215,-1.5092]]
    weights = [.04631,.16014,.29604,.49751]
    assert _geometric_median(values, weights) == pytest.approx(values[-1])
