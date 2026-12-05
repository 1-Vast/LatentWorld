import numpy as np
import pytest

from src.world import trajectory
from src.world.data import Archive, GeneStats
from src.world.training import file_hash
from src.tasks.rna_trajectory_evaluation import _observed_dynamics, evaluate_rollout
from test_rollout_controls import ClockModel
from test_trajectory_evaluation import archive_data


def test_zero_changes_and_missing_shared_panel():
    start = np.array([3., np.nan])
    end = np.array([5., np.nan])
    panel = np.array([True, False])
    zero = _observed_dynamics(start, start, start, end, panel)
    assert zero["direction_cosine"] is None and zero["amplitude_ratio"] == 0.
    assert zero["displacement_rmse"] == zero["endpoint_rmse"] == 2.
    zero_truth = _observed_dynamics(start, end, start, start, panel)
    assert zero_truth["direction_cosine"] is zero_truth["amplitude_ratio"] is None
    empty = _observed_dynamics(start, end, start, end, np.zeros(2, bool))
    assert empty.pop("genes") == 0 and all(v is None for v in empty.values())


def test_interval_and_prefix_use_open_states_and_full_measured_populations(tmp_path, monkeypatch):
    class LinearModel(ClockModel):
        def step(self, state, action, reference, *, event, elapsed_hours, source_kind):
            return {**state, "z":state["z"]+event.item()}

        def decode(self, z):
            return z+3.

    data = archive_data()
    first = data["step_index"]==0
    data["source_time_hours"] = (12*data["step_index"]).astype("f")
    data["source_valid"][:,-1] = data["target_valid"][:,-1] = False
    # Every sample sees just one valid cell at inference, but all three have a
    # vote in the measured mean. Last cell is padding and genes differ by edge.
    data["source_x"][:] = np.array([0,2,11,200])[None,:,None] + (~first)[:,None,None]
    data["target_x"][:] = data["source_x"] + data["event"][:,None,None]
    for side in ("source","target"):
        data[side+"_observed"][first,6:] = False
        data[side+"_observed"][~first,:2] = False
    path = tmp_path/"edges.npz"
    stats = GeneStats(np.zeros(8),np.ones(8),np.ones(8))

    def run():
        np.savez(path,**data)
        cp = dict(schema=Archive(path,"endpoint").schema(),archive_hash=file_hash(path))
        monkeypatch.setattr(trajectory,"load_stepper",lambda *args:(LinearModel(),cp,stats))
        return evaluate_rollout(None,path,cap=1)

    result = run()
    h1, h2 = (result["horizons"][h]["observed_dynamics"] for h in ("1","2"))
    assert h1["interval"] == h1["from_origin"]
    assert h1["interval"]["displacement_rmse"]["paths"] == 2  # shared first edges counted once
    for row in result["rows"]:
        once, total = (row["observed_dynamics"][k] for k in ("interval","from_origin"))
        assert once["genes"] == 6
        assert total["genes"] == (6 if row["horizon"]==1 else 4)
        assert once["direction_cosine"] == pytest.approx(1.)
        assert once["amplitude_ratio"] == pytest.approx(1.)
        assert total["displacement_rmse"] == pytest.approx(0.,abs=1e-6)
        # A capped one-cell population has one of three decoded starting means.
        expected = np.abs(np.array([0,2,11])+3.-13./3.)
        assert min(abs(expected-total["start_rmse"])) < 1e-6
    held = data["split"]=="test"
    data["target_x"][held & first] += 10
    data["source_x"][held & ~first] += 10
    changed = run()["horizons"]["2"]["observed_dynamics"]
    assert changed["from_origin"] == h2["from_origin"]
    assert changed["interval"]["endpoint_rmse"] == h2["interval"]["endpoint_rmse"]
    assert changed["interval"]["displacement_rmse"]["group_macro"] == pytest.approx(10.)
