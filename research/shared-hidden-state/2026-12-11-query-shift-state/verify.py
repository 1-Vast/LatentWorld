"""Independent rollout and scoring for the saved predictive-query states."""

import json
from pathlib import Path
import sys

import numpy as np


def one_step(states, m):
    a,b=np.moveaxis(states,1,0)
    next_far=a@m[:a.shape[1]]+b@m[a.shape[1]:]
    return np.stack((b,next_far),axis=1)


def assert_small(a,b,errors):
    e=float(np.max(np.abs(a-b)))
    errors.append(e)
    assert e<1e-10


def check_rollout(archive,pred,fold,errors):
    with np.load(archive,allow_pickle=False) as f:
        q=f["source"]
        m=f["move"]
        saved=f["open"]
        actual=f["fresh"]
        a=one_step(q,m)
        b=one_step(a,m)
        rebuilt=np.stack((q,a,b),axis=1)
        assert_small(rebuilt,saved,errors)
        r2=lambda points:f["mean"]+points@f["reader"]
        assert_small(r2(rebuilt[:,:,0]),pred["shift"][fold],errors)
        full=np.stack((q[:,0],actual[:,0],actual[:,1]),axis=1)
        assert_small(r2(full),pred["shift_observed"][fold],errors)
        assert_small(r2(full),pred["query_direct_observed"][fold],errors)
        far=np.stack((q[:,0],a[:,0],actual[:,1]),axis=1)
        assert_small(r2(far),pred["shift_update_far_only"][fold],errors)
        alt=a+(actual-a)[::-1]
        assert_small(r2(np.stack((q[:,0],alt[:,0],alt[:,1]),axis=1)),
                     pred["shift_swap_observation"][fold],errors)
        foreign=a[:,0]+(a[:,1]-a[:,0])[::-1]
        assert_small(r2(np.stack((q[:,0],a[:,0],foreign),axis=1)),
                     pred["shift_swap_increment"][fold],errors)
        assert_small(r2(np.stack((q[:,0],a[:,0],a[:,0]),axis=1)),
                     pred["shift_skip_increment"][fold],errors)
        alt=one_step(q,f["shuffled_move"])
        alt2=one_step(alt,f["shuffled_move"])
        assert_small(r2(np.stack((q[:,0],alt[:,0],alt2[:,0]),axis=1)),
                     pred["shift_shuffled_transition"][fold],errors)
        assert not np.intersect1d(f["train"],f["held"]).size
        return len(q)*saved.shape[1]


def check_scores(p,y,reps,method,held,groups,e):
    a,b=np.triu_indices(p.shape[-1],1)
    diff=p-y
    branches=diff[...,a]-diff[...,b]
    twobranch=branches[:,0]-branches[:,1]
    assert_small(np.sqrt((branches**2).mean(axis=(0,1,3))),method["pair_rmse"],e)
    assert_small(np.sqrt((twobranch**2).mean(axis=(0,2))),method["double_rmse"],e)
    ties=(p.max(axis=-1,keepdims=True)-p)<=1e-12
    actual=y.max(axis=-1)-(ties*y).sum(-1)/ties.sum(-1)
    assert_small(actual.mean((0,1)),method["regret"],e)
    for label in range(len(groups)):
        assert_small(actual[held==label].mean(0),method["regrets_by_lineage"][str(label)],e)
    rm=(reps.max(axis=-2,keepdims=True)-reps)<=1e-12
    wins=reps.argmax(axis=-2)
    stable=(rm.sum(axis=-2)==1).all(-1)&(wins==wins[...,:1]).all(-1)
    opp=stable[:,0]&stable[:,1]&(wins[:,0,:,0]!=wins[:,1,:,0])
    right=(p.argmax(-1)==wins[...,0])&(ties.sum(-1)==1)
    strict=right[:,0]&right[:,1]&opp
    np.testing.assert_array_equal(opp.sum(0),method["opposite"])
    np.testing.assert_array_equal(strict.sum(0),method["strict"])


def verify(folder):
    losses,max_diff=[],[]
    points,comparisons=0,0
    stated=json.loads((folder/"scores.json").read_text())
    with np.load(folder/"predictions.npz",allow_pickle=False) as f:
        held=f["held"]
        for k in range(len(held)):
            points+=check_rollout(folder/f"fold_{k:02d}.npz",f,k,max_diff)
        t,r=f["truth"][held],f["reps"][held]
        select={"all":np.arange(t.shape[-1]),"held_queries":f["held_queries"]}
        if len(f["pair"])==2: select["previous_fixed_pair"]=f["pair"]
        for method,flags in stated["scores"].items():
            for tag,s in select.items():
                check_scores(f[method][...,s],t[...,s],r[...,s,:],flags[tag],held,f["groups"],losses)
                comparisons+=1
    return dict(checked_state_replays=points, checked_score_blocks=comparisons,
                loss_max=float(max(losses)),state_max=float(max(max_diff)))


if __name__=="__main__":
    print(json.dumps({Path(x).name:verify(Path(x)) for x in sys.argv[1:]},indent=2,allow_nan=False))
