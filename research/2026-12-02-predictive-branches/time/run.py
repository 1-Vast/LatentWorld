"""Carry RNA stage hypotheses across two measured physical intervals."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax


MODELS = {"affine":0., "tangent":.5}


def data(root):
    with np.load(root/"development-panels.npz",allow_pickle=False) as f:
        for name, days, durations in [("Cuomo",[0,1,2,3],[(1.,1.)]),("Jerber",[11,30,52],[(19.,22.)])]:
            role = f[name+"_split"]
            x = f[name+"_x"].astype(float)
            dates = np.asarray(days,float)
            assert np.allclose(np.diff(dates)*24,f[name+"_hours"])
            yield name,dates,x[role=="train"],x[role=="test"],f[name+"_group"][role=="test"],durations
    with np.load(root/"wot.npz",allow_pickle=False) as f:
        for cond in ("Dox","2i","serum"):
            def subset(batch):
                ix = np.flatnonzero((f["condition"]==cond)&(f["batch"]==batch))
                ix = ix[np.argsort(f["days"][ix])]
                return f["days"][ix],f["x"][None,ix].astype(float)
            dates,train = subset("C1")
            other,test = subset("C2")
            assert np.array_equal(dates,other)
            yield "WOT_"+cond,dates,train,test,np.array(["C2"]),[(.5,.5),(1.,1.)]


def schedule(dates,a,b):
    pos = {float(t):i for i,t in enumerate(dates)}
    return np.array([(i,pos[t+a],pos[t+a+b]) for i,t in enumerate(dates)
                     if t+a in pos and t+a+b in pos],dtype=int)


def score_dist(values,weights,truth):
    values = values.reshape(-1,values.shape[-1])
    weights = weights.ravel()
    # Exact finite-distribution energy score in RMS gene units.
    dist = cdist(values,values)
    return float((weights@np.linalg.norm(values-truth,axis=1) -
                  .5*(weights@dist@weights))/np.sqrt(values.shape[1]))


def transport(x, src, dest, ref, tangent, retain, strength):
    r = x-ref[src]
    parallel = np.sum(r*tangent[src],axis=-1,keepdims=True)
    return ref[dest]+retain*(r+strength*parallel*(tangent[dest]-tangent[src]))


def predict(x, triples, clock, dates, ref, tangent, intervals, strength):
    i,j,k = triples.T
    a,b = intervals
    def mass(z,ix):
        return softmax(clock.evidence(z[None],(dates[ix]-clock.origin)/clock.span)[0])
    def step(z,s,t,h):
        return transport(z,s,t,ref,tangent,2**(-h/clock.span),strength)
    q = mass(x,i)
    prior = np.full(len(i),1./len(i))
    mid = step(x,i,j,a)
    coherent = step(mid,j,k,b)
    mixed = step(mid[None,:,:],j[:,None],k[:,None],b)
    prod = q[:,None]*q[None,:]
    midbar = q@mid
    reclock_q = mass(midbar,j)
    reclock = step(midbar,j,k,b)
    h = int(np.argmax(q))
    distribution = dict(joint=(coherent,q),remixed=(mixed,prod),schedule=(coherent,prior),
                        hard=(coherent[h:h+1],np.ones(1)),reclock=(reclock,reclock_q),
                        carry=(x[None],np.ones(1)))
    return distribution,mid,q,reclock_q


def summarize(v, groups):
    return float(np.mean([np.mean(v[groups==g]) for g in np.unique(groups)]))


def evaluate(model, name, train, test, groups, dates, intervals, args):
    a,b = intervals
    triples = schedule(dates,a,b)
    ref = train.mean(0)
    tangent = np.gradient(ref,dates,axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-12)
    path = f"{name}_{a:g}_{b:g}"
    archive = {"dates":dates,"triples":triples,"ref":ref,"tangent":tangent,"intervals":intervals}
    who = np.repeat(np.arange(len(test)),len(triples))
    actual = np.tile(np.arange(len(triples)),len(test))
    start, middle, endpoint = triples[actual].T
    x = test[who,start]
    truth, observed_mid = test[who,endpoint], test[who,middle]
    group = groups[who]
    archive.update(who=who,actual=actual,x=x,truth=truth,observed_mid=observed_mid,group=group)
    result = dict(n_trajectories=len(test),n_queries=len(x),candidate_count=len(triples),
                  dates=dates.tolist(),triples=triples.tolist(),models={})
    for title,strength in MODELS.items():
        pred = {}
        energy = {}
        cache = {}
        for s,src in enumerate(x):
            dist,mid,q,second_q = predict(src,triples,model,dates,ref,tangent,intervals,strength)
            # The two information controls are constructed only after all blind forecasts.
            h = actual[s]
            oracle = transport(observed_mid[s],middle[s],endpoint[s],ref,tangent,2**(-b/model.span),strength)
            dist.update(known=(dist["joint"][0][h:h+1],np.ones(1)),restart=(oracle[None],np.ones(1)))
            for key,(values,prob) in dist.items():
                values = values.reshape(-1,src.size)
                prob = prob.ravel()
                pred.setdefault(key,[]).append(prob@values)
                energy.setdefault(key,[]).append(score_dist(values,prob,truth[s]))
            for key,value in dict(mid=mid,q=q,second_q=second_q,midpoint=q@mid,
                                  joint_paths=dist["joint"][0]).items():
                cache.setdefault(key,[]).append(value)
        cache = {k:np.asarray(v) for k,v in cache.items()}
        pred = {k:np.asarray(v) for k,v in pred.items()}
        energy = {k:np.asarray(v) for k,v in energy.items()}
        error = {k:np.sqrt(np.mean((v-truth)**2,axis=1)) for k,v in pred.items()}
        dep = np.sqrt(np.mean((pred["joint"]-pred["remixed"])**2,axis=1))
        miderr = np.sqrt(np.mean((cache["midpoint"]-observed_mid)**2,axis=1))
        z = dict(rmse={k:summarize(v,group) for k,v in error.items()},
                 energy={k:summarize(v,group) for k,v in energy.items()},
                 rms_prediction_difference=summarize(dep,group),
                 intermediate_rmse=summarize(miderr,group),
                 max_prediction_difference=float(abs(pred["joint"]-pred["remixed"]).max()),
                 by_group={str(g):{"rmse":{k:float(v[group==g].mean()) for k,v in error.items()},
                                   "energy":{k:float(v[group==g].mean()) for k,v in energy.items()}}
                           for g in np.unique(group)})
        q = cache["q"]
        assert np.allclose(q.sum(1),1)
        result.update(top1=summarize((q.argmax(1)==actual).astype(float),group),
                      effective_candidates=summarize(1./(q*q).sum(1),group))
        if strength==0. or len(triples)==1:
            assert z["max_prediction_difference"]<1e-10
        result["models"][title] = z
        for kind,d in (("cache",cache),("pred",pred),("energy",energy)):
            archive.update({f"{title}_{kind}_{k}":v for k,v in d.items()})
    np.savez_compressed(args.out/(path+".npz"),**archive)
    return path,result


def main(args):
    sys.path.insert(0,str(args.adapter))
    from time_adapter import TimeAdapter
    args.out.mkdir(exist_ok=True,parents=True)
    out = {}
    for name,dates,train,test,groups,interval_list in data(args.archive):
        training = train.reshape(-1,train.shape[-1])
        labels = np.tile(dates,len(train))
        model = TimeAdapter.fit(training,labels,"day",use_unlabelled=False)
        model.save(args.out/(name+"_clock.npz"))
        for intervals in interval_list:
            spec,rec = evaluate(model,name,train,test,groups,dates,intervals,args)
            out[spec] = rec
            print(spec,rec["n_queries"],rec["models"]["tangent"]["rmse"],flush=True)
    files = [args.archive/"development-panels.npz",args.archive/"wot.npz",args.adapter/"time_adapter.py"]
    final = dict(sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},panels=out)
    (args.out/"scores.json").write_text(json.dumps(final,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for k in ("archive","adapter","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    main(parser.parse_args())
