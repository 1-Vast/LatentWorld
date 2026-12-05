import numpy as np
import pytest

from src.tasks.rna_trajectory_evaluation import first_leg_change_scores


def edge(group, origin, change, forecast=None, *, genes=(True,), action="a", hours=24,
         plate=None, arm=None, initial=0.):
    start = np.full(len(genes), initial)
    row = dict(group=group, start_id=origin, target_id="end-"+origin,
               backgrounds=("cell",), context=(), durations=(hours,), schedule=(action,),
               start_rna=start, truth=start+change, panel=np.array(genes), plate=plate, evaluation_arm=arm)
    if forecast is not None:
        row["prediction"] = start+forecast
    return row


def test_observed_reference_balances_origins_and_groups_and_scores_matched_swap():
    # G1 contributes (1 + 3)/2 even with three endpoints of the second origin.
    train = [edge("G1","a",[1.])] + [edge("G1","b",[3.]) for _ in range(3)] + [edge("G2","c",[8.])]
    held = [edge("H1","d",[7.],[7.],initial=80.), edge("H2","e",[9.],[9.],initial=30.),
            edge("H3","f",[500.],[4.],action="unseen"),edge("H4","g",[5.],[5.],hours=None)]
    result = first_leg_change_scores(train, held)
    assert result["candidate_rows"] == 4
    ref = result["reference_matched"]
    assert ref["rows"] == ref["origins"] == ref["groups"] == 2
    assert ref["common_rmse"] == 3 and ref["own_rmse"] == 0
    assert ref["excess_cosine"] == ref["excess_norm_ratio"] == 1
    swap = result["swap_matched"]
    assert swap["swap_rmse"] == 2 and swap["own_rmse"] == 0
    assert result["within_plate"]["r2"] is None
    assert all(r["training_groups_min"] == 2 for r in result["rows"])


def test_panels_and_unmatched_origins_are_not_silently_compared():
    train = [edge("A","a",[4.,100.,700.],genes=(True,False,False))]
    a = edge("X","same",[4.,-10.,0.],[4.,10.,4.],genes=(True,True,True))
    b = edge("Y","same",[6.,0.,8.],[7.,10.,11.],genes=(True,False,True))
    c = edge("Z","different",[3.,3.,3.],[1.,1.,1.],genes=(False,True,True))
    result = first_leg_change_scores(train, [a,b,c])
    assert result["reference_matched"]["rows"] == 2
    assert result["reference_matched"]["own_rmse"] == .5
    assert result["reference_matched"]["common_rmse"] == 1
    assert result["rows"][0]["genes"] == 1
    assert result["rows"][0]["excess_cosine"] is None
    assert result["rows"][0]["excess_norm_ratio"] is None
    assert result["swap_matched"]["rows"] == 0
    assert result["swap_matched"]["swap_rmse"] is None


def test_centering_is_posthoc_plate_arm_clock_specific_and_handles_zero_variance():
    # Each pair is missing the mean level by a different constant. Forecasting
    # twice the real within-pair spread gives a centered R2 of exactly zero.
    held = [edge(str(i),str(i),[v],[p],plate=plate,arm=arm,hours=h)
            for i,(v,p,plate,arm,h) in enumerate([(1,100,"P","a",24),(3,104,"P","a",24),
                                                  (10,-100,"P","b",24),(14,-92,"P","b",24),
                                                  (20,12,"P","a",48),(21,14,"P","a",48),
                                                  (999,-300,"other","a",24)])]
    report = first_leg_change_scores([],held)
    s = report["within_plate"]
    assert s["strata"] == 3 and s["rows"] == 6 and s["r2"] == pytest.approx(0.)
    assert report["reference_matched"]["rows"] == 0
    for r in held:
        r["truth"] = np.array([.1])
    assert first_leg_change_scores([],held)["within_plate"]["r2"] is None
    for r in held:
        r["plate"] = None
    result = first_leg_change_scores([],held)["within_plate"]
    assert result["strata"] == 0 and result["r2"] is None
