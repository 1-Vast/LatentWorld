"""Replay held-out actions from saved rates and independently audit decisions."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import experiment as ex


def ranks(pred):
    top = np.isclose(pred, np.min(pred), atol=1e-10, rtol=0)
    return top / top.sum()


def loss(y, pred):
    return ranks(pred) @ (y - min(y))


def reweight(model, r):
    pri, f1, f2 = ex.components(model, r)
    change = np.log(r["a1"] / r["a0"])
    first = f1 * ex.DAYS
    z = np.array([change[1]-change[0], np.mean(change)])
    m = np.stack((first[:,1] - first[:,0], np.mean(first,axis=1)), axis=1)
    log_weights=np.log(pri.clip(1e-300)) - np.sum((z-m)**2 / (2 * model["sigma"]**2),axis=1)
    w = np.exp(log_weights-log_weights.max())
    w /= w.sum()
    # Explicit summation of two terminal counts, without calling utility().
    g = np.log((np.exp(ex.DAYS*f2) * r["a1"][None,None,:]).sum(-1) / r["a1"].sum())
    return w @ g, pri @ g, w, pri


def main():
    rows={(r["line"],r["dose"],r["m"],r["sentinel"]):r for r in ex.orig.extract() if r["y"] is not None}
    scored=json.loads(Path("predictions.json").read_text())
    totals=json.loads(Path("scores.json").read_text())
    W=dict(np.load("weights.npz"))
    err=0.; score_error=0.; label_error=0.; ratio_change=0.
    diagnostics={}
    for scope in ("dose","system","parent"):
        ss=[r for r in scored if r["scope"]==scope]
        all_losses=defaultdict(dict)
        paths=defaultdict(list)
        for s in ss:
            key=(s["line"],s["dose"],s["mix"],s["sentinel"])
            r=rows[key]
            label_error=max(label_error,np.max(np.abs(r["y"]-s["y"])))
            loss_key=s["line"],s["dose"],s["mix"]
            for method,pred in s["pred"].items():
                val=np.mean([loss(r["y"],np.array(p)) for p in pred])
                all_losses[method].setdefault(loss_key,[]).append(val)
            for kind in ["full","ratio"]:
                prefix="/".join(map(str,(scope,r["line"],r["dose"],kind)))+"/"
                model={k[len(prefix):]:v for k,v in W.items() if k.startswith(prefix)}
                if kind=="ratio":
                    ratio_change=max(ratio_change,np.max(np.abs(ex.forecast(model,r,kind)-
                                     ex.forecast(model,dict(r,a1=r["a1"]*7),kind))))
                else:
                    after,before,w,prior=reweight(model,r)
                    err=max(err,np.max(np.abs(after-s["pred"]["belief_full"][0])),
                            np.max(np.abs(before-s["pred"]["freeze_full"][0])))
                    moves=not np.array_equal(ranks(after),ranks(before))
                    harms=loss(r["y"],after)-loss(r["y"],before)
                    paths[loss_key].append((moves,harms,np.sum(abs(w-prior))/2))
        for k,items in all_losses.items():
            calc=np.mean([np.mean(v) for v in items.values()])
            score_error=max(score_error,abs(calc-totals[scope]["all"]["methods"][k]["regret"]))
        events=np.concatenate(list(paths.values()),axis=0)
        changes=[np.mean(x,axis=0)[1] for x in paths.values()]
        diagnostics[scope]=dict(menus=len(paths),rotations=len(events),choice_changes=int(sum(events[:,0])),
            rotational_regret_improved=int(sum(events[:,1]<-1e-10)), rotational_regret_worse=int(sum(events[:,1]>1e-10)),
            distinct_menus_improved=int(sum(np.array(changes)<-1e-10)),distinct_menus_worse=int(sum(np.array(changes)>1e-10)),
            median_posterior_prior_total_variation=float(np.median(events[:,2])))
    assert max(err,score_error,label_error,ratio_change)<1e-11
    # Verified inability to label familial modes: rates are estimated from coarse phenotypes only.
    out=dict(action_vectors=len(scored),checked_raw_complete_menus=len(rows)//3,
             raw_outcome_difference=float(label_error),manual_forecast_max_difference=float(err),
             independent_regret_max_difference=float(score_error),partial_observation_rescaling_max_difference=float(ratio_change),
             update_attribution=diagnostics)
    Path("verification.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
