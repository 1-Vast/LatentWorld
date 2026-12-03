"""One released functional holdout, with independent development and evaluation commands."""
from pathlib import Path
import hashlib,itertools,json,pickle,sys
import numpy as np
from data import busch,split
from model import Head,SPECS,first,loss,metrics

OUT=Path("results")
OUT.mkdir(exist_ok=True)
LANES=("observed","forecast","mixed","trained_forecast")


def dump(path,x):
    (OUT/path).write_text(json.dumps(x,allow_nan=False,indent=2)+"\n")


def digest(v):return hashlib.sha256(np.ascontiguousarray(v,dtype="<f8").tobytes()).hexdigest()


def member(d,tr,g,lane):
    x=first(d,tr,tr) if lane=="trained_forecast" else d.delta[tr]
    b=d.y[tr].mean(0)
    return dict(tr=tr,g=g,x=x,reps=[d.reps[k] for k in tr],head=Head(b),p=np.tile(b,(len(tr),1)),b=b,
                observed=d.delta[[g]],forecast=first(d,tr,[g]),vp=np.stack([b,b]))


def devloss(label,y,v):
    scores=[loss(y,p) for p in v]
    return scores[0] if label=="observed" else np.mean(scores) if label=="mixed" else scores[1]


def develop():
    d=busch();tr,held=split(d)
    # Preserve all frozen common components before any optimization.
    anchors={"final":d.y[tr].mean(0)}
    for g in tr:anchors["exclude_"+str(g)]=d.y[tr[tr!=g]].mean(0)
    np.savez(OUT/"frozen_baselines.npz",**anchors)
    locks={}
    for lane in LANES:
        folds=[member(d,tr[tr!=g],g,lane) for g in tr]
        loss0=np.mean([devloss(lane,d.y[r["g"]],r["vp"]) for r in folds])
        rounds=[]
        for k,spec in enumerate(SPECS):
            proposals=[]; newloss=[]; maxchange=0.
            for r in folds:
                h,x,idx=r["head"],r["x"],r["tr"]
                block=h.propose(x,r["reps"],d.y[idx],spec,r["p"])
                feat,coef=block
                delta=feat(x)@coef
                change=feat(np.vstack([r["observed"],r["forecast"]]))@coef
                newvp=r["vp"]+change
                maxchange=max(maxchange,float(abs(change).max()),float(abs(delta).max()))
                assert np.max(abs(delta.mean(0)))<1e-8
                newloss.append(devloss(lane,d.y[r["g"]],newvp))
                proposals.append((block,delta,newvp))
            value=float(np.mean(newloss));keep=value < loss0-1e-10
            rounds.append(dict(round=k+1,spec=spec,before=float(loss0),proposal=value,accepted=bool(keep),maxchange=maxchange))
            if keep:
                for r,(block,delta,newvp) in zip(folds,proposals):
                    r["head"].blocks.append(block);r["p"]+=delta;r["vp"]=newvp
                loss0=value
        for r in folds: assert np.max(abs(r["p"].mean(0)-r["b"]))<1e-8
        locks[lane]=rounds
    dump("lock.json",dict(train=[d.ids[i] for i in tr],held=[d.ids[i] for i in held],baselines={k:digest(v) for k,v in anchors.items()},lanes=locks))
    print(hashlib.sha256((OUT/"lock.json").read_bytes()).hexdigest())


def fit(d,tr,y,base,lane,path):
    x=first(d,tr,tr) if lane=="trained_forecast" else d.delta[tr]
    h=Head(base);p=h.predict(x)
    for r in path:
        if r["accepted"]:
            b=h.propose(x,[d.reps[k] for k in tr],y[tr],r["spec"],p)
            h.blocks.append(b);p+=b[0](x)@b[1]
    assert max(abs(p.mean(0)-base))<1e-8 and np.array_equal(h.base,base)
    return h


def assess(d,tr,he,y,baseline,lock,outprefix,archive,menus=None):
    unit_metrics={}; diagnostics=[]
    for lane,path in lock["lanes"].items():
        h=fit(d,tr,y,baseline,lane,path)
        (OUT/"weights").mkdir(exist_ok=True)
        with (OUT/"weights"/(outprefix+"_"+lane+".pkl")).open("wb") as fp:pickle.dump(h,fp)
        forecast=first(d,tr,he)
        # Each valid test donor has other donors with the same protocol in this split.
        oracle=h.predict(d.delta[he]); point=h.predict(forecast)
        if menus is None:groups={i:[(np.arange(y.shape[1]),y[i])] for i in he}
        else:groups=menus
        report={}
        def record(key,i,samples):
            vals=[]
            for j,(act,true) in enumerate(groups[i]):
                stats=[metrics(true,q[act]) for q in samples]
                vals.append({k:np.mean([v[k] for v in stats]) for k in stats[0]})
                tag=f"{outprefix}_{lane}_{d.ids[i]}_{j}_{key}"
                archive[tag]=np.array([q[act] for q in samples]); archive[tag+"_truth"]=true
            report.setdefault(key,{})[d.ids[i]]={k:float(np.mean([a[k] for a in vals])) for k in vals[0]}
        for k,i in enumerate(he):
            same=[j for j in tr if d.protocol[j]==d.protocol[i]] or list(tr)
            pool=h.predict(d.delta[same]).mean(0)
            partners=[j for j,u in enumerate(he) if u!=i and d.protocol[u]==d.protocol[i]]
            swap_obs=d.delta[[he[j] for j in partners]]
            swap_pred=forecast[partners]
            direct=y[same].mean(0)
            # Allow a direct baseline to use distinguishing source RNA when such RNA exists.
            src=d.s[same]; ds=src-src.mean(0)
            if len(same)>1 and np.max(np.ptp(src,axis=0))>1e-9:
                gram=ds@ds.T; reg=max(np.trace(gram)/len(same),1e-8)
                direct=direct+(d.s[i]-src.mean(0))@ds.T@np.linalg.solve(gram+reg*np.eye(len(same)),y[same]-direct)
            methods=dict(measured=oracle[[k]],predicted=point[[k]],common=baseline[None],zero=np.zeros_like(baseline[None]),
                direct=direct[None],marginal=pool[None],matched_measured_swap=h.predict(swap_obs),matched_predicted_swap=h.predict(swap_pred))
            if menus is None:
                other=he[d.protocol[he]==d.protocol[i]]
                methods["test_protocol_hindsight"]=y[other].mean(0)[None]
                for rr in (0,1):
                    methods["rna_half"+str(rr)]=h.predict(d.reps[i][[rr]]) if len(d.reps[i])>rr else oracle[[k]]
            for name,v in methods.items():record(name,i,v)
            if lane=="mixed":
                ref=d.delta[tr].mean(0)
                diagnostics.append(dict(unit=d.ids[i],protocol=str(d.protocol[i]),rmse_forecast=float(np.sqrt(np.mean((forecast[k]-d.delta[i])**2))),
                  rmse_training_mean=float(np.sqrt(np.mean((ref-d.delta[i])**2))),rmse_matched_swap=float(np.mean(np.sqrt(((swap_pred-d.delta[i])**2).mean(1)))),
                  max_forecast_separation_within_protocol=float(abs(swap_pred-forecast[k]).max()),functional_gap=float(np.sqrt(np.mean((oracle[k]-point[k])**2)))))
        unit_metrics[lane]=report
    return unit_metrics,diagnostics


def summarize(report):
    return {lane:{name:{k:float(np.mean([row[k] for row in units.values()])) for k in next(iter(units.values()))} for name,units in m.items()} for lane,m in report.items()}


def test(expected):
    assert hashlib.sha256((OUT/"lock.json").read_bytes()).hexdigest()==expected
    lock=json.loads((OUT/"lock.json").read_text())
    d=busch();tr,he=split(d); frozen=np.load(OUT/"frozen_baselines.npz")
    assert lock["held"]==[d.ids[i] for i in he] and all(digest(frozen[k])==v for k,v in lock["baselines"].items())
    raw={}; result={}; details={}
    for name,y,reps in (("primary",d.y,d.repy),("dose_series",d.area,d.area_rep)):
        baseline=frozen["final"] if name=="primary" else y[tr].mean(0)
        detail,diag=assess(d,tr,he,y,baseline,lock,name,raw)
        repeat=[]
        for i in he:
            for r in (0,1):
                repeat.append(metrics(reps[i,:,1-r],reps[i,:,r]))
                raw[f"{name}_{d.ids[i]}_functional_reps"]=reps[i]
        result[name]=dict(metrics=summarize(detail),diagnosis=diag,replicate_crosschoice={k:float(np.mean([v[k] for v in repeat])) for k in repeat[0]})
        details[name]=detail
    np.savez_compressed(OUT/"predictions.npz",**raw)
    dump("scored_units.json",details)
    dump("summary.json",result)
    dump("cohort.json",dict(genes=len(d.genes),actions=d.acts,train=lock["train"],held=lock["held"],rna_samples=d.samples,
          protocols={d.ids[i]:str(d.protocol[i]) for i in range(len(d.ids))},splitting_unit="clone",shared_parent="WM989 A6-G3"))
    print(json.dumps(result["primary"]["metrics"]["mixed"]))


if __name__=="__main__":
    if sys.argv[1]=="develop":develop()
    elif sys.argv[1]=="test":test(sys.argv[2])
