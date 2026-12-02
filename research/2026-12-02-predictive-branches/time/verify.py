"""Reconstruct dates, time posteriors, every path and both scores without training code."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist


def populations(name,root):
    if name in ("Cuomo","Jerber"):
        with np.load(root/"development-panels.npz") as f:
            hours = f[name+"_hours"].astype(np.float64)
            t = np.r_[0.,np.cumsum(hours/24.)]+(11 if name=="Jerber" else 0)
            role = f[name+"_split"]
            return t,f[name+"_x"][role=="train"],f[name+"_x"][role=="test"],f[name+"_group"][role=="test"]
    with np.load(root/"wot.npz") as f:
        items = []
        for batch in ("C1","C2"):
            ix = np.flatnonzero((f["condition"]==name[4:])&(f["batch"]==batch))
            order = ix[f["days"][ix].argsort()]
            items.append(f["x"][None,order])
        return f["days"][order],items[0],items[1],np.array(["C2"])


def move(x,old,new,u,v,retain,beta):
    residual = x-old
    along = (residual*u).sum(axis=-1,keepdims=True)
    return new+retain*(residual-beta*along*u+beta*along*v)


def energy(values,prob,y):
    d = np.sqrt(np.mean((values-y)**2,axis=1))
    ix,jx = np.triu_indices(len(values),1)
    pair = pdist(values)/np.sqrt(y.size)
    return float(prob@d-(prob[ix]*prob[jx])@pair)


def check(args):
    report = json.loads((args.out/"scores.json").read_text(encoding="utf8"))
    for p in (args.archive/"development-panels.npz",args.archive/"wot.npz",args.adapter/"time_adapter.py"):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==report["sha256"][p.name]
    assert len(report["panels"])==8
    errors = {"source":0., "weights_and_paths":0., "posterior_marginals":0., "scores":0.}
    def same(a,b,label):
        a,b = np.asarray(a),np.asarray(b)
        assert a.shape==b.shape,(a.shape,b.shape,label)
        d = float(np.max(np.abs(a-b)))
        errors[label] = max(errors[label],d)
        assert np.isfinite(d) and d<1e-8,(label,d)
    checked = 0
    for key, summary in report["panels"].items():
        name, d1,d2 = key.rsplit("_",2)
        a,b = float(d1),float(d2)
        d,train,test,groups = populations(name,args.archive)
        train = train.astype(float)
        triple = np.array([(s,m,t) for s in range(len(d)) for m in range(s+1,len(d))
                           for t in range(m+1,len(d)) if d[m]-d[s]==a and d[t]-d[m]==b])
        i,j,k = triple.T
        with np.load(args.out/(name+"_clock.npz"),allow_pickle=False) as clock:
            scale = np.maximum(.05,train.reshape(-1,train.shape[-1]).std(0))
            ref = train.mean(0)
            var = np.mean(((train-ref)/scale)**2,axis=-1)
            temperature = max(.01,.025*np.mean(((ref[-1]-ref[0])/scale)**2),.25*np.median(var))
            same(scale,clock["scale"],"weights_and_paths")
            same(temperature,clock["temperature"],"weights_and_paths")
        def posterior(x,stages):
            log = -np.mean(((x-ref[stages])/scale)**2,axis=1)/(2*temperature)
            q = np.exp(log-log.max())
            return q/q.sum()
        u = np.gradient(ref,d,axis=0)
        u = u/np.maximum(1e-12,np.sqrt((u*u).sum(1,keepdims=True)))
        rho = [2**(-step/(d[-1]-d[0])) for step in (a,b)]
        with np.load(args.out/(key+".npz"),allow_pickle=False) as src:
            # Load compressed arrays once; subsequent row checks use memory views.
            arr = dict(src)
        for got,want in ((arr["dates"],d),(arr["triples"],triple),(arr["ref"],ref),(arr["tangent"],u)):
            try:
                same(got,want,"source")
            except AssertionError as exc:
                raise AssertionError((key,"dates/triples/reference/tangent",got.shape)) from exc
        n = len(test)*len(triple)
        assert n==summary["n_queries"]
        ids = arr["who"]
        actual = arr["actual"]
        same(ids,np.repeat(np.arange(len(test)),len(triple)),"source")
        same(actual,np.tile(np.arange(len(triple)),len(test)),"source")
        assert np.array_equal(arr["group"],groups[ids])
        for label,stages in (("x",i),("observed_mid",j),("truth",k)):
            same(arr[label],test[ids,stages[actual]],"source")
        def macro(v):
            return np.mean([np.mean(v[arr["group"]==g]) for g in np.unique(arr["group"])])
        for title,beta in (("affine",0.),("tangent",.5)):
            s = summary["models"][title]
            allpred = {h:[] for h in s["rmse"]}
            allenergy = {h:[] for h in allpred}
            allmid,correct,eff = [],[],[]
            for row,(x,y,h) in enumerate(zip(arr["x"],arr["truth"],actual)):
                q = posterior(x,i)
                stage_mid = move(x,ref[i],ref[j],u[i],u[j],rho[0],beta)
                mixed = np.stack([move(stage_mid,ref[z],ref[last],u[z],u[last],rho[1],beta)
                                  for z,last in zip(j,k)])
                diag = mixed[np.arange(len(i)),np.arange(len(i))]
                mass = np.outer(q,q)
                same(mass.sum(0),q,"posterior_marginals")
                same(mass.sum(1),q,"posterior_marginals")
                midmean = (q[:,None]*stage_mid).sum(0)
                r = posterior(midmean,j)
                for label,value in (("mid",stage_mid),("q",q),("second_q",r),("midpoint",midmean),("joint_paths",diag)):
                    same(arr[title+"_cache_"+label][row],value,"weights_and_paths")
                hard = np.argmax(q)
                oracle = move(arr["observed_mid"][row],ref[j[h]],ref[k[h]],u[j[h]],u[k[h]],rho[1],beta)
                bundle = dict(joint=(diag,q),remixed=(mixed.reshape(-1,x.size),mass.ravel()),
                              hard=(diag[[hard]],np.ones(1)),known=(diag[[h]],np.ones(1)),
                              carry=(x[None],np.ones(1)),restart=(oracle[None],np.ones(1)),
                              schedule=(diag,np.full(len(q),1/len(q))),
                              reclock=(move(midmean,ref[j],ref[k],u[j],u[k],rho[1],beta),r))
                for method,(v,w) in bundle.items():
                    mean = (v*w[:,None]).sum(0)
                    value = energy(v,w,y)
                    same(arr[title+"_pred_"+method][row],mean,"weights_and_paths")
                    same(arr[title+"_energy_"+method][row],value,"scores")
                    allpred[method].append(mean)
                    allenergy[method].append(value)
                allmid.append(midmean)
                correct.append(hard==h)
                eff.append(1/(q@q))
            same(macro(np.array(correct)),summary["top1"],"scores")
            same(macro(np.array(eff)),summary["effective_candidates"],"scores")
            def rms(pred,target):
                return np.sqrt(np.mean((np.asarray(pred)-target)**2,axis=1))
            for method,v in allpred.items():
                err = rms(v,arr["truth"])
                en = np.asarray(allenergy[method])
                same(macro(err),s["rmse"][method],"scores")
                same(macro(en),s["energy"][method],"scores")
                for group, metrics in s["by_group"].items():
                    mask = arr["group"].astype(str)==group
                    same(err[mask].mean(),metrics["rmse"][method],"scores")
                    same(en[mask].mean(),metrics["energy"][method],"scores")
            dmax = np.max(abs(np.asarray(allpred["joint"])-allpred["remixed"]))
            same(dmax,s["max_prediction_difference"],"scores")
            same(macro(rms(allpred["joint"],allpred["remixed"])),s["rms_prediction_difference"],"scores")
            same(macro(rms(allmid,arr["observed_mid"])),s["intermediate_rmse"],"scores")
            if beta==0 or len(triple)==1:
                assert dmax<1e-10
        checked += n
    z = dict(panels=8,queries=checked,models_per_query=2,methods_per_model=8,max_abs_error=errors)
    (args.out/"verification.json").write_text(json.dumps(z,indent=2)+"\n",encoding="utf8")
    print(z,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for k in ("archive","adapter","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    check(parser.parse_args())
