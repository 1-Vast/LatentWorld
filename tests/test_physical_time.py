import numpy as np
import pytest

from main import hours_from_archive
from src.world.compact import CompactPopulationPredictor
from src.world.physical_time import PhysicalTimeTransition, StageClock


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


def test_stage_posterior_runs_candidates_on_existing_compact_transition():
    rng = np.random.default_rng(36)
    dates = [0., 4., 8., 13.]
    genes = ["a", "b", "c"]
    expression = (rng.normal(size=(6, 4, 3)) * .1
                  + np.array(dates)[None, :, None] * np.array([.5, -.2, .3]))
    clock = StageClock.fit(expression, dates, feature_names=genes, condition_id="culture")
    model = CompactPopulationPredictor.fit(expression, [4., 4., 5.], feature_names=genes, rank=2, steps=1)
    initial = expression[[0, 1], [0, 1]]

    result = model.predict_with_clock(initial, [4.], clock=clock, condition_id="culture")
    np.testing.assert_array_equal(result.start_stages, [0, 1])
    np.testing.assert_array_equal(result.target_stages, [[1], [2]])
    np.testing.assert_array_equal(result.probability.argmax(axis=1), [0, 1])
    np.testing.assert_allclose(result.probability.sum(axis=1), 1.)
    for origin in result.start_stages:
        direct = model.predict(initial, [4.], start_stage=int(origin))
        np.testing.assert_allclose(result.expression[:, origin], direct)
    expected = np.einsum("bc,bcsg->bsg", result.probability, result.expression.numpy())
    np.testing.assert_allclose(result.mean(), expected, rtol=1e-6, atol=1e-7)
    assert len(result.origin_states) == 2
    assert len(result.states) == 2 and not np.allclose(result.states[0][0], result.states[1][0])

    known = model.predict_with_clock(initial, [8., 5.], clock=clock, condition_id="culture", start_stage=0)
    edge_by_edge = model.predict(initial, [4., 4., 5.], start_stage=0)
    np.testing.assert_array_equal(known.probability, [[1.], [1.]])
    np.testing.assert_allclose(known.mean(), edge_by_edge[:, [1, 2]])
    with pytest.raises(ValueError, match="no measured schedule"):
        model.predict_with_clock(initial, [3.], clock=clock, condition_id="culture")
    with pytest.raises(ValueError, match="culture condition"):
        model.predict_with_clock(initial, [4.], clock=clock, condition_id="different")


def test_stage_clock_fits_only_dated_snapshots_and_reuses_the_complete_fit():
    features = ["a", "b"]
    fit_args = dict(feature_names=features, condition_id="culture")
    x = np.array([[8., -3.], [1., 2.], [1e12, -1e12], [10., -5.], [12., -1.]])
    clock = StageClock.fit_snapshots(x, [24., 0., np.nan, 24., 48.], **fit_args)
    np.testing.assert_array_equal(clock.times, [0., 24., 48.])
    np.testing.assert_array_equal(clock.anchor_counts, [1, 2, 1])
    np.testing.assert_array_equal(clock.reference, [[1., 2.], [9., -4.], [12., -1.]])
    np.testing.assert_allclose(clock.scale, x[[0, 1, 3, 4]].std(axis=0))
    assert clock.unanchored_count == 1

    histories = np.arange(12, dtype=float).reshape(3, 2, 2)
    complete = StageClock.fit(histories, [0., 24.], **fit_args)
    flat = StageClock.fit_snapshots(histories.reshape(6, 2), [0., 24.] * 3, **fit_args)
    np.testing.assert_array_equal(complete.reference, flat.reference)
    np.testing.assert_array_equal(complete.scale, flat.scale)
    assert complete.temperature == flat.temperature and complete.unanchored_count == 0
    with pytest.raises(ValueError, match="two distinct dated hours"):
        StageClock.fit_snapshots(x, [np.nan, 0., np.nan, 0., np.nan], **fit_args)
    with pytest.raises(ValueError, match="finite observation hour"):
        StageClock.fit_snapshots(x, [np.inf, 0., np.nan, 24., 48.], **fit_args)


def test_clock_continuation_conditions_retained_states_without_encoding_again(monkeypatch):
    rng = np.random.default_rng(24)
    genes = ["a", "b", "c"]
    dates = [0., 4., 8., 12., 17., 21.]
    x = rng.normal(size=(6, len(dates), len(genes)))
    fit_args = dict(feature_names=genes, condition_id="culture")
    clock = StageClock.fit(x, dates, **fit_args)
    model = CompactPopulationPredictor.fit(x, np.diff(dates), feature_names=genes, rank=2, steps=1)
    source = x[:2, 1]
    query = dict(clock=clock, condition_id="culture")
    first = model.predict_with_clock(source, [4.], **query)
    whole = model.predict_with_clock(source, [4., 4.], **query)
    np.testing.assert_array_equal(first.start_stages, [0, 1, 2, 4])
    np.testing.assert_array_equal(whole.start_stages, [0, 1])

    def fail(*_):
        pytest.fail("continuation encoded RNA again")

    monkeypatch.setattr(model, "encode", fail)
    second = model.continue_with_clock(first, [4.], clock=clock)
    np.testing.assert_array_equal(second.start_stages, whole.start_stages)
    np.testing.assert_array_equal(second.target_stages, whole.target_stages[:, 1:])
    probability = first.probability[:, :2]
    np.testing.assert_allclose(second.probability, probability / probability.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(second.probability, whole.probability)
    np.testing.assert_array_equal(second.expression, whole.expression[:, :, 1:])
    for i in range(2):
        assert second.origin_states[i] is first.origin_states[i]
        np.testing.assert_array_equal(second.states[i][0], whole.states[i][1])

    seen = []

    def next_step(state, hours):
        seen.append(state)
        return model.step(state, hours)

    extension = clock.continue_rollout(first, [4.], step=next_step, decode=model.decode)
    np.testing.assert_array_equal(extension.expression, second.expression)
    assert len(seen) == 2 and all(state is first.states[i][-1] for i, state in enumerate(seen))
    with pytest.raises(ValueError, match="original fitted clock"):
        model.continue_with_clock(first, [4.], clock=StageClock.fit(x, dates, **fit_args))
    with pytest.raises(ValueError, match="no measured schedule"):
        model.continue_with_clock(second, [100.], clock=clock)
