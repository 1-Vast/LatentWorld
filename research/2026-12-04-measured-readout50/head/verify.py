"""Re-score frozen arrays directly against observed endpoints; no model tuning."""
import json
from pathlib import Path
from itertools import combinations

import numpy as np
from experiment import HOME, external, history, dump, digest
from readout import Fit, Panel, splits

errors=[]


def check(x,y):
    d=float(np.max(np.abs(np.asanyarray(x)-np.asanyarray(y))))
    assert d<2e-8,d
    errors.append(d)


def score(y,p):
    n=y.shape[1]
    win=np.abs(p-p.max(1)[:,None])<=1e-10
    weight=win/win.sum(1)[:,None]
    hit=np.abs(y-y.max(1)[:,None])<=1e-10
    sign=np.zeros(len(y))
    for j in range(n-1):
        sign+=(np.sign(y[:,j,None]-y[:,j+1:])*np.sign(p[:,j,None]-p[:,j+1:])).sum(1)
    return dict(regret=y.max(1)-np.einsum("ij,ij->i",weight,y),top_hit=(weight*hit).sum(1),
                pair_rmse=np.std(y-p,axis=1)*np.sqrt(2*n/(n-1)),pair_direction=.5+sign/(n*(n-1)))


def reduce(r,g,t):
    return np.array([np.mean([np.mean(r[(g==i)&(t==j)]) for j in sorted(set(t[g==i]))]) for i in sorted(set(g))])


def verify_development():
    result={}; cfg=json.loads((HOME/"lock.json").read_text())
    logs=json.loads((HOME/"rounds.json").read_text())
    for lane,rounds in logs.items():
        data=np.load(HOME/"predictions"/("dev_"+lane+".npz"))
        def objective(key):
            objectives=[]
            for label in ["Busch","A673"]:
                y,g,t,scale=[data[label+"_"+x] for x in ["truth","ids","stage","scale"]]
                p=data[(label+"_common") if key==0 else str(key)+"_"+label]
                s=score(y,p)
                objectives.append(np.mean(reduce((s["regret"]+.025*s["pair_rmse"])/scale,g,t)))
            return np.mean(objectives)
        best=objective(0);initial=best; selected=None; accepted=[]; unique=set()
        for r in rounds:
            s=objective(r["round"])
            check(r["incumbent"],best);check(r["trial"],s)
            mark=s<best-1e-10
            assert mark==r["accept"]
            unique.add(r["prediction_sha256"])
            if mark:
                best=s
                selected=r["spec"]
                accepted.append(r["round"])
        assert selected==cfg["selected"][lane] and len(unique)==50
        result[lane]=dict(initial=initial,final=best,accepted=accepted,unique=len(unique),
                          changed_choice_rounds=sum(x["changed_choices"]>0 for x in rounds))
    return result


def verify_confirm():
    summary=json.loads((HOME/"confirmation.json").read_text());result={}; leak={}
    for d in external():
        tag=d.name
        pred=np.load(HOME/"predictions"/(tag+".npz"));y=d.y[pred["ix"]]
        check(y,pred["y"])
        if d.rep is not None:check(d.rep[pred["ix"]],pred["rep"])
        g,t=d.ids[pred["ix"]],d.stage[pred["ix"]]
        assert np.array_equal(g,pred["ids"]) and np.array_equal(t,pred["stages"])
        per={}
        for model,ref in summary[tag]["metrics"].items():
            v=score(y,pred[model])
            for metric,n in ref.items():
                check(reduce(v[metric],g,t).mean(),n)
            per[model]=reduce(v["regret"],g,t)
            if d.rep is not None:
                for rr in range(d.rep.shape[2]):
                    got=score(d.rep[pred["ix"],:,rr],pred[model])["regret"]
                    check(reduce(got,g,t).mean(),summary[tag]["replicate_regret"][model][rr])
        for model,ref in summary[tag]["differences"].items():
            delta=per["own"]-per[model]
            check(delta,ref["by_origin"]);check(delta.mean(),ref["delta"])
            check(max((delta.sum()-a)/(len(delta)-1) for a in delta),ref["max_leaveone"])
        result[tag]=dict(keys=len(summary[tag]["metrics"]),forecast_vectors=len(summary[tag]["metrics"])*len(y),
                         origins=len(set(g)),real_menus=len(set(zip(g,t))))
        if tag=="CHLA9_low":
            rng=np.random.default_rng(724)
            tr,i,j=next(splits(d)); te=np.unique(np.r_[i,j])
            yp,rp=d.y.copy(),d.rep.copy()
            yp[te]=rng.normal(size=yp[te].shape);rp[te]=rng.normal(size=rp[te].shape)
            poisoned=Panel(d.name,d.ids,d.stage,d.start,d.mid,yp,rp,d.actions)
            ff=[Fit(candidate,tr) for candidate in [d,poisoned]]
            chosen=json.loads((HOME/"lock.json").read_text())["selected"]
            for lane,spec in chosen.items():
                args=d.start[i],d.mid[i],d.stage[i],spec,lane
                aa,bb=[f.predict(*args) for f in ff]
                check(aa,bb)
                changed=ff[0].predict(d.start[i],d.start[i]+(d.mid[j]-d.start[j]),d.stage[i],spec,lane)
                leak[lane]=dict(held_label_effect=float(abs(aa-bb).max()),held_mid_swap_effect=float(abs(aa-changed).max()))
    return result,leak


def replay():
    other=HOME/"replay"
    text=["lock.json","rounds.json","confirmation.json"]
    for name in text: assert digest(HOME/name)==digest(other/name)
    count=0; frames=0
    for a in sorted((HOME/"predictions").glob("*.npz")):
        if a.name=="Busch_screens.npz":continue
        b=other/"predictions"/a.name
        left,right=np.load(a),np.load(b)
        assert set(left.files)==set(right.files)
        for key in left.files:
            assert np.array_equal(left[key],right[key],equal_nan=True) if np.issubdtype(left[key].dtype,np.number) else np.array_equal(left[key],right[key])
            count+=1
        frames+=1
    return dict(text_equal=text,archives=frames,numerical_or_label_arrays_equal=count)


if __name__=="__main__":
    dev=verify_development();sc,leak=verify_confirm();r=replay()
    dump("verification.json",dict(dev=dev,external=sc,leak=leak,replay=r,scoring_checks=len(errors),maximum_difference=max(errors)))
