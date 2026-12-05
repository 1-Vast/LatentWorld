import numpy as np
import pytest
import torch

from src.world import trajectory
from src.world.blocks import masked_mean
from src.world.data import Archive, GeneStats
from src.world.training import file_hash
from src.tasks.rna_trajectory_evaluation import _calibrate_common, _branch_scores, _first_references, evaluate_rollout
from test_trajectory_evaluation import archive_data


def contrast(group, origin, effect, panel=(True,True)):
    rows = []
    for arm in ("A","B"):
        truth = np.array(effect if arm=="A" else [0.,0.],dtype=float)
        rows.append(dict(group=group,start_id=origin,start_signature=origin,target_id=origin+arm,
                         prestep_id=origin,trajectory=origin+arm,schedule=(arm,),durations=(24.,),
                         origin_clock=(),backgrounds=("b",),context=(),panel=np.array(panel),
                         prediction=np.zeros(2),truth=truth))
    return rows


def test_shrinkage_uses_development_only_and_reports_matched_genes():
    train = (contrast("a","u",[0.,0.],(True,False)) + contrast("a","v",[4.,0.],(True,False))
             + contrast("b","w",[6.,0.],(True,False)))
    # The training mean on the supported first gene is ((0+4)/2+6)/2=4.
    val = contrast("v","x",[2.,999.])
    calibration = _calibrate_common(train,val,leave_group_out=False)
    assert calibration == dict(coefficient=.5,calibration_pairs=1,calibration_groups=1,source="val")
    for measured in ([1.,400.],[7.,400.]):
        held = contrast("held","h",measured)
        scores = _branch_scores(held,train,None,calibration["coefficient"])
        assert scores["controls"]["shrunk_common"]["pairs"]==0
        partial = scores["residual"]["comparisons"]["shrunk_common"]
        assert partial["pairs"]==partial["origins"]==partial["groups"]==1
        assert partial["method_rmse"]==pytest.approx(abs(measured[0]-2.))
        assert partial["open_rmse"]==pytest.approx(measured[0])
    # With just one train group, self-calibration has no independent contrast.
    lone = contrast("only","u",[3.,1.]) + contrast("only","v",[7.,5.])
    report = _calibrate_common(lone,lone,leave_group_out=True)
    assert report["coefficient"] is None and report["calibration_pairs"]==0
    # Opposite responses validate that the entire held group is excluded from its mean.
    opposite = contrast("a","a",[10.,10.]) + contrast("b","b",[-10.,-10.])
    assert _calibrate_common(opposite,opposite,leave_group_out=True)["coefficient"]==0.


def test_first_reference_balances_unique_origins_and_training_groups():
    def row(group,origin,value):
        return dict(first_key="same",group=group,start_id=origin,start_signature=origin,
                    first_change=torch.tensor([[value]]))
    values = [row("a","u",0.),row("a","u",0.),row("a","v",4.),row("b","w",8.)]
    change,groups = _first_references(values)["same"]
    assert groups==2 and change.item()==5.


class ClockModel(torch.nn.Module):
    @property
    def world(self):
        return self

    def initial_state(self,source):
        return {key:source[name] for key,name in (("z","x"),("valid","valid"),("source_time_hours","source_time_hours"))}

    def state_mean(self,state):
        return masked_mean(state["z"],state["valid"])

    def action(self,condition):
        return condition["intensity"]

    reference = action

    def decode(self,z):
        return z

    def step(self,state,action,reference,*,event,elapsed_hours,source_kind):
        t = state["source_time_hours"]
        z = state["z"]
        # The first displacement depends on every origin cell. Later actions read
        # their changed cell values nonlinearly, together with the advanced clock.
        out = 2*z+1 if event.item()==1 else .1*z.square()+event.item()+t.item()/12
        return {**state,"z":out.masked_fill(~state["valid"][...,None],0),"source_time_hours":t+elapsed_hours}


def test_skip_preserves_cells_clock_and_all_later_events(tmp_path,monkeypatch):
    data = archive_data()
    n = len(data["split"])
    final = np.flatnonzero(data["step_index"]==1)
    for key,v in list(data.items()):
        if v.ndim and len(v)==n:
            after = v[final].copy()
            if key=="source_id":
                after = data["target_id"][final]
            if key=="target_id":
                after = np.char.add(after,"-final")
            if key=="step_index":
                after[:] = 2
            if key=="source_x":
                after = data["target_x"][final]
            data[key] = np.concatenate((v,after))
    data["source_time_hours"] = (12*data["step_index"]).astype("f")
    # Padded cells contain real numbers but have no vote in a mean or loss.
    data["source_valid"][:,-1] = False
    data["target_valid"][:,-1] = False
    path = tmp_path/"edges.npz"
    model = ClockModel()
    stats = GeneStats(np.zeros(8),np.ones(8),np.ones(8))

    def run():
        np.savez(path,**data)
        cp = dict(schema=Archive(path,"endpoint").schema(),archive_hash=file_hash(path))
        monkeypatch.setattr(trajectory,"load_stepper",lambda *args:(model,cp,stats))
        return evaluate_rollout(None,path)

    result = run()
    train = (data["split"]=="train") & (data["step_index"]==0)
    change = data["source_x"][train,:3].mean((0,1))+1
    rows = {r["trajectory"]:r for r in result["rows"] if r["horizon"]==3}
    for i in np.flatnonzero((data["split"]=="test") & (data["step_index"]==0)):
        chain = np.flatnonzero(data["trajectory_id"]==data["trajectory_id"][i])
        z = data["source_x"][i,:3]+change
        for j in chain[1:]:
            z = .1*z**2+data["event"][j]+data["source_time_hours"][j]/12
        delta = z.mean(0)-data["target_x"][chain[-1],:3].mean(0)
        row = rows[data["trajectory_id"][i]]
        assert row["skip_first_specific"] == pytest.approx(np.sqrt(np.mean(delta**2)),abs=2.e-6)
        assert row["first_reference_groups"]==2
    controls = result["horizons"]["3"]["branches"]["controls"]
    assert controls["skip_first_specific"]["pairs"]==2
    assert result["horizons"]["1"]["scores"]["skip_first_specific"]["paths"]==0
    # Unshared first-stage background makes only the new matched control unavailable.
    data["background_id"] = np.where(data["split"]=="test","cold",data["background_id"])
    cold = run()["horizons"]["3"]
    assert cold["scores"]["skip_first_specific"]["paths"]==cold["scores"]["skip_first_matched_open"]["paths"]==0
    assert cold["scores"]["open"]["paths"]==4
