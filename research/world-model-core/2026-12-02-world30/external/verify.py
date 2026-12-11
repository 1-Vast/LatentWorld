"""Replay ERK selections and all held-out predictions from measured time series in NumPy."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


def features(builder, x, actions, origin):
    x, axes = np.broadcast_arrays(x, actions[..., :1])
    del axes
    ac = np.broadcast_to(actions, x.shape[:-1]+(5,))
    design = builder.features(x.reshape(-1,3), ac.reshape(-1,5))
    if origin is not None:
        past = np.broadcast_to(origin,x.shape[:-1]+(2,)).reshape(-1,2)
        c = ac.reshape(-1,5)
        design = np.c_[design,past,past*c[:,:1],past*c[:,1:2]]
    return design, x.shape[:-1]


def apply(builder, x, actions, w, origin):
    design, dims = features(builder, x, actions, origin)
    delta=(design@w).reshape(dims+(2,))
    anchor=np.broadcast_to(x[...,:1],dims+(1,))
    return np.concatenate([anchor+delta,anchor],axis=-1)


def contrast(builder, mid, actions, w, start, history):
    readings=apply(builder,mid,actions,w,history)[...,:2]-start
    return (readings[...,1,:]-readings[...,0,:])


def quantity(builder, sample, mode, weights, idx, direct=False):
    x=(sample["x"]-weights["location"])/weights["scale"]
    if mode=="one":
        x=np.repeat(x[...,:1],3,axis=-1)
    origin=(x[...,:2]-x[...,1:]) if mode=="carry" else None
    a,b=sample["a"],sample["b"]
    if direct:
        f,_=features(builder,x,a,None)
        g,_=features(builder,x,b,None)
        coef=weights[f"direct_{mode}_{idx}"]
        y=(np.c_[f,g[:,1:],b[...,0].reshape(-1,1)*f]@coef).reshape(x.shape[:-1]+(2,))
        return (y[:,1]-y[:,0])*weights["scale"], None
    w=weights[f"{mode}_{idx}"]
    mid=apply(builder,x,a,w,origin)
    value=contrast(builder,mid,b,w,x[...,:1],origin)*weights["scale"]
    return value,(x,mid,origin,w)


def main(args):
    sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert sha(args.prior_verify)=="5bfc10ced0ed8118e3d37ef5e1f26fac38cfec57074a968a1219bd68fa696086"
    spec=importlib.util.spec_from_file_location("independent_erk_windows",args.prior_verify)
    builder=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    r=json.loads((args.out/"scores.json").read_bytes())
    selection=json.loads((args.out/"selection.json").read_bytes())
    assert r["predictor_sha256"]==sha(Path(__file__).with_name("memory.py"))
    raw=[getattr(args,k) or Path(default) for k,(default,_) in zip(("durations","first","second"),builder.ARCHIVES)]
    assert [sha(p) for p in raw]==[v for _,v in builder.ARCHIVES]==[r["raw_sha256"][k] for k in ("durations","first","second")]
    groups=builder.read_windows(raw)
    train=[q for q in groups if q["r"]<=2]
    dev=[q for q in groups if q["r"]==3]
    test=[q for q in groups if q["r"]>=4]
    assert [len(train),len(dev),len(test)]==[36,18,96]
    errors,counts=defaultdict(float),defaultdict(int)
    def check(name,a,b):
        a,b=np.asarray(a),np.asarray(b)
        assert a.shape==b.shape,(name,a.shape,b.shape)
        err=float(np.max(np.abs(a-b)))
        assert err<2e-8,(name,err)
        errors[name]=max(errors[name],err)
        counts[name]+=1
    with np.load(args.out/"weights.npz",allow_pickle=False) as file:
        weights=dict(file)
    start=np.concatenate([q["x"] for q in train])
    check("calibration",start.mean(),weights["location"])
    check("calibration",start.std(),weights["scale"])
    active=("one","three","carry","direct_one","direct_three")
    selected={}
    assert selection["penalties"]==[0.00025,0.001,0.004]
    for name in active:
        values=[]
        for i in range(3):
            scored=[]
            for q in dev:
                pred,_=quantity(builder,q,name.removeprefix("direct_"),weights,i,name.startswith("direct"))
                scored.append((q,builder.rmse(pred-q["truth"])))
            val=builder.macro(scored)
            check("development",val,selection["development"][i][name])
            check("development",val,r["development"][i][name])
            values.append(val)
        selected[name]=int(np.argmin(values))
        assert selected[name]==selection["indices"][name]
        assert selection["penalties"][selected[name]]==r["chosen"][name]
    rec={(q["panel"],q["pair"]):q for q in r["records"]}
    assert len(rec)==96
    means={}
    for q in train:
        key=q["w"],q["code"]
        means.setdefault(key,[]).append(q["truth"])
    means={k:np.concatenate(v).mean(0) for k,v in means.items()}
    metrics=defaultdict(list)
    with np.load(args.out/"predictions.npz",allow_pickle=False) as values:
        for q in test:
            label=f'{q["panel"]}_k{q["k"]}_'
            val={}
            truth=q["truth"]
            check("raw_truth",truth,values[label+"truth"])
            for name in active:
                val[name],context=quantity(builder,q,name.removeprefix("direct_"),weights,selected[name],name.startswith("direct"))
                if name=="carry":
                    x,mid,mem,w=context
                    a=x[...,:1]
                    scale=weights["scale"]
                    y=(q["m"]-weights["location"])/scale
                    val["restart"]=contrast(builder,y,q["b"],w,a,mem)*scale
                    val["no_update"]=contrast(builder,np.repeat(a,3,axis=-1),q["b"],w,a,mem)*scale
                    n=len(a)
                    inc=mid[...,:2]-a
                    anchor=np.broadcast_to(a[:,None],(n,n,2,1))
                    step_swapped=np.concatenate([anchor+inc[None,:],anchor],axis=-1)
                    own_mid=np.broadcast_to(mid[:,None],(n,n,2,3))
                    other_mem=np.broadcast_to(mem[None,:],(n,n,2,2))
                    schedules=np.broadcast_to(q["b"][:,None],(n,n,2,5))
                    for key,zm,hm in (("swap_update",step_swapped,mem[:,None]),("swap_memory",own_mid,other_mem)):
                        pred=contrast(builder,zm,schedules,w,anchor,hm)*scale
                        error=(pred-truth[:,None])**2
                        mse=error[~np.eye(n,dtype=bool)].reshape(n,n-1,2).mean(1)
                        check("exchange_mse",mse,values[label+key+"_mse"])
                        sc=mse.mean(0)**.5
                        check("row",sc.mean(),rec[q["panel"],q["k"]][key])
                        metrics[key].append((q,sc.mean()))
            m=np.array([np.interp(q["w"],[5,10,15],[means[w,q["code"]][j] for w in (5,10,15)]) for j in (0,1)])
            val["mean"]=np.broadcast_to(m,truth.shape)
            assert len(truth)==rec[q["panel"],q["k"]]["n"]
            for key,arr in val.items():
                check("prediction",arr,values[label+key])
                sc=builder.rmse(arr-truth)
                check("row",sc,rec[q["panel"],q["k"]][key])
                metrics[key].append((q,sc))
    for k,sc in metrics.items():
        check("macro",builder.macro(sc),r["macro"][k])
        for rep,subset in r["by_repeat"].items():
            check("repeat",builder.macro([v for v in sc if v[0]["r"]==int(rep)]),subset[k])
        for width,subset in r["by_width"].items():
            check("width",builder.macro([v for v in sc if v[0]["w"]==int(width)]),subset[k])
    checks=dict(counts=counts,max_abs_error=errors,n_repeats=2,n_window_groups=len(test),
                n_paired_tracks=sum(len(q["ids"]) for q in test),selected_indices=selected)
    (args.out/"verification.json").write_text(json.dumps(checks,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(checks,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-verify",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    for k in ("durations","first","second"):
        parser.add_argument("--"+k,type=Path)
    main(parser.parse_args())
