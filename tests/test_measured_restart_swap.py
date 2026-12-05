import numpy as np
import pytest
import torch

from src.world.action import ActionConfig, ConditionedExperiment
from src.world import LatentWorld, WorldConfig
from src.world.data import Archive, GeneStats
from src.world.training import FORMAT, file_hash
from src.tasks.rna_trajectory_evaluation import _measured_restart_control, evaluate_rollout
from test_trajectory_evaluation import archive_data


def test_measured_restart_donor_balance_and_recipient_action():
    def row(group, mid, action, level, sample=None):
        end = mid + "-" + action
        value = np.array([level * (1 if action == "A" else 2.)])
        physical = ("study", sample or mid)
        return dict(group=group, start_id=group, start_signature=group, trajectory=end, target_id=end,
                    origin_clock=(), backgrounds=("line","line"), durations=(12.,24.), context=(),
                    schedule=("first", action), panel=np.array([True]), truth=value,
                    restart_key="matched-protocol", prestep_id=mid, restart_sample=physical,
                    restart_samples={physical,("study",end)}, restart_vector=value, level=level)

    # B was recorded only for the recipient. To compare arms the other measured
    # populations must be run through B, even when their own recorded arm was A.
    own = [row("r","r0", "A",0.),row("r","r0", "B",0.)]
    donors = [row("d","d1","A",2.),row("d","d2","A",4.),row("e","e1","A",9.)]
    alias = row("different-label","alias","A",100.,"r0")
    def replay(donor, recipient):
        return np.array([donor["level"] * (1 if recipient["schedule"][-1]=="A" else 2.)])
    result = _measured_restart_control(own + donors + [alias],replay)
    pair = result["last_action_after_shared_measured_state"]
    assert pair["eligible"]==pair["candidates"]==1
    assert pair["own_rmse"]==0.
    assert pair["swapped_rmse"]==pytest.approx(((2+4)/2+9)/2)
    assert pair["rows"][0]["donor_groups"]==2 and pair["rows"][0]["donor_observations"]==3
    endpoint = result["endpoints"]["rows"][1]
    assert endpoint["own"]==0. and endpoint["swapped"]==pytest.approx(12.)
    # Two distinct recipient middle observations do not establish a single
    # state from which both counterfactual branches can be restarted.
    different_mid = [own[0],row("r","other","B",1.)]
    missing = _measured_restart_control(different_mid + donors,replay)["last_action_after_shared_measured_state"]
    assert missing["candidates"]==1 and missing["eligible"]==0 and missing["own_rmse"] is None


def test_native_restart_matches_clocks_background_panel_and_geometry(tmp_path):
    torch.manual_seed(11)
    torch.set_num_threads(1)
    p=archive_data()
    n=len(p["split"])
    p.update(source_time_hours=np.asarray(p["step_index"]*12,dtype="f"),context_names=np.array(["condition"]),
             context_x=np.zeros((n,1),"f"),context_mask=np.ones((n,1),bool),
             coords=np.zeros((n,4,2),"f"),coord_valid=np.ones((n,4),bool))
    target=tmp_path/"paths.npz"
    np.savez(target,**p)
    a=Archive(target,"endpoint")
    wc=WorldConfig.small(8,width=16,heads=2,groups=4,latent=8,action_dim=4,context_dim=1)
    ac=ActionConfig({"structure":1},dim=4)
    model=ConditionedExperiment(LatentWorld(wc),ac,"pretreatment")
    cp=dict(format=FORMAT,stage="endpoint",schema=a.schema(),stats=GeneStats.fit(a).state(),
            world_config=wc.to_dict(),action_config=ac.to_dict(),world_state=model.world.state_dict(),
            action_state=model.action_encoder.state_dict(),gene_groups=model.world.encoder.gene_groups.tolist())
    checkpoint=tmp_path/"fitted.pt"
    def run(pack):
        np.savez(target,**pack)
        torch.save(dict(cp,archive_hash=file_hash(target)),checkpoint)
        return evaluate_rollout(checkpoint,target)["horizons"]

    by=run(p)
    assert "measured_restart_control" not in by["1"]
    second=by["2"]["measured_restart_control"]
    assert second["endpoints"]["eligible"]==4
    assert second["endpoints"]["own_rmse"]==pytest.approx(by["2"]["scores"]["restart"]["group_macro_rmse"])
    pair=second["last_action_after_shared_measured_state"]
    assert pair["eligible"]==2 and pair["groups"]==2
    for section, count in ((second["endpoints"], 4), (pair, 2)):
        matched = section["all_methods_matched"]
        assert (matched["eligible"], matched["groups"]) == (count, 2)
        assert all(score is not None for score in matched["group_macro_rmse"].values())
        assert matched["group_macro_rmse"]["measured_state_swap"] == section["swapped_rmse"]
    # Real middle observations remain swappable on a cold plate background even
    # when there is no train-only reference for skipping the first update.
    cold = dict(p, background_id=np.where(p["split"]=="test", "cold", p["background_id"]))
    cold_control = run(cold)["2"]["measured_restart_control"]["endpoints"]
    assert cold_control["eligible"]==4
    assert cold_control["all_methods_matched"]["eligible"]==0
    assert set(cold_control["all_methods_matched"]["group_macro_rmse"].values()) == {None}
    # One of the two held groups has different clock / background / geometry /
    # measured RNA support. Such rows still have a factual restart.
    mask=(p["group_id"]=="test-0") & (p["step_index"]==1)
    for field in ("context_x","coords","source_observed","source_time_hours","elapsed_hours"):
        other=dict(p);other[field]=p[field].copy()
        if field=="source_observed":
            other[field][mask,0]=False
            other["target_observed"]=other[field].copy()
        elif field=="source_time_hours":
            other[field][p["group_id"]=="test-0"]+=24.
        else:
            other[field][mask]+=1.
        out=run(other)["2"]
        assert out["scores"]["restart"]["paths"]==4
        assert out["measured_restart_control"]["endpoints"]["eligible"]==0
        assert out["measured_restart_control"]["endpoints"]["swapped_rmse"] is None
