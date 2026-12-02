import numpy as np
import pytest

from main import hours_from_archive
from src.world.compact import CompactPopulationPredictor
from src.world.physical_time import PhysicalTimeTransition


def test_clock_supports_partial_dates_real_intervals_and_source_only_reuse(tmp_path):
    rng = np.random.default_rng(80)
    dates = np.array([0., 6., 18., 42.])
    genes = ["a", "b", "c"]
    x = rng.normal(size=(8,4,3)) + dates[None,:,None]*np.array([.1,.03,-.2])[None,None]
    model = PhysicalTimeTransition.fit(x,dates,feature_names=genes,condition_id="culture")
    args = dict(feature_names=genes,condition_id="culture",start_hours=[6.,np.nan])
    start = model.initial_state(x[:2,1],**args)
    np.testing.assert_allclose(model.readout(start), x[:2,1], atol=1e-12)
    np.testing.assert_allclose(start.probability.sum(1),1)
    assert start.hours[0,0]==6 and start.probability[0,0]==1
    pred, times = model.rollout(start,[2.,4.,7.])
    direct, _ = model.rollout(start,[13.])
    np.testing.assert_allclose(pred[:,-1],direct[:,0],atol=1e-12)
    np.testing.assert_allclose(times[0],[8.,12.,19.])
    zero = model.step(start,0)
    np.testing.assert_allclose(model.readout(zero),x[:2,1],atol=1e-12)
    model.save(tmp_path/"f.pt")
    restored = CompactPopulationPredictor.load(tmp_path/"f.pt")
    initial = restored.initial_state(x[:2,1],**args)
    replay,_ = restored.rollout(initial,[2.,4.,7.])
    np.testing.assert_array_equal(replay,pred)
    with pytest.raises(ValueError,match="condition"):
        model.initial_state(x[0,1],feature_names=genes,condition_id="other")
    with pytest.raises(ValueError,match="nonnegative"):
        model.step(start,-1.)


def test_single_observed_culture_and_units():
    x=np.array([[[2.,4.],[3.,5.],[6.,8.]]])
    genes=["g","h"]
    m=PhysicalTimeTransition.fit(x,[0.,6.,12.],feature_names=genes,condition_id="c")
    start=m.initial_state(x[:,0]+2,feature_names=genes,condition_id="c",start_hours=0)
    assert m.loadings.shape[-1]==0
    future,_=m.rollout(start,[6.,6.])
    np.testing.assert_allclose(future,x[:,1:]+np.array([1.,.5])[None,:,None])
    np.testing.assert_array_equal(hours_from_archive({"elapsed_days":[.25,.5]},"elapsed"),[6,12])
    with pytest.raises(ValueError,match="single unit"):
        hours_from_archive({"elapsed_hours":[6],"elapsed_days":[.25]},"elapsed")
    with pytest.raises(ValueError,match="increase"):
        PhysicalTimeTransition.fit(x,[0,6,6],feature_names=genes,condition_id="c")
