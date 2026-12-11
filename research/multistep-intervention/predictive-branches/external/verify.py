"""Independent NumPy replay from minute-indexed signals, saved weights and schedules."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def design(z,ctx):
    y,m,p = np.moveaxis(z,-1,0)
    a,w,prev,age,h = np.moveaxis(ctx,-1,0)
    d,net = y-m,y-p
    return np.stack((np.ones_like(y),y,d,net,a,w,prev,age,h,a*w,a*prev,a*age,a*h,
                     w*d,w*net,a*y,a*d,a*net,np.tanh(d)*net),axis=-1)


def step(z,ctx,coef):
    next_coords = z[...,0,None]+design(z,ctx)@coef
    return np.concatenate((next_coords,z[...,0,None]),axis=-1)


def metric(err):
    return float(np.mean(np.sqrt(np.mean(np.square(err.reshape(-1,2)),axis=0))))


def check(args):
    report = json.loads((args.out/"scores.json").read_text(encoding="utf8"))
    weights = dict(np.load(args.out/"weights.npz",allow_pickle=False))
    source = {}
    for slot, label in enumerate(("durations","first","second")):
        path = getattr(args,label)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==report["input_sha256"][label]
        with np.load(path,allow_pickle=False) as f:
            for key in f:
                if not key.endswith("_y"):
                    continue
                pref = key[:-2]
                panel = pref if not slot else f"p10_{pref}_v{slot}"
                source[panel] = tuple(f[pref+"_"+s] for s in ("y","time","light"))
    assert set(report["split"]["train"])=={f"p{w}_r{r}_v1" for w in (5,10,15) for r in (1,2,3)}
    assert set(report["split"]["test"])==set(source)-set(report["split"]["train"])
    maxima = {"source":0., "weights":0., "scores":0., "macro":0.}
    def equal(group, actual, expected):
        assert np.shape(actual)==np.shape(expected)
        err = float(np.max(np.abs(np.asarray(actual)-expected)))
        maxima[group] = max(maxima[group],err)
        assert np.isfinite(err) and err<1e-8, (group,err)
    stored = np.load(args.out/"predictions.npz",allow_pickle=False)
    records = []
    for row in report["records"]:
        panel, key = row["panel"], row["pair"]
        tag = f"{panel}_k{key}_"
        signal,times,pulses = source[panel]
        w = row["width"]
        minutes = list(row["minutes"])
        ix = np.searchsorted(times,minutes)
        assert abs(ix[1]-ix[0]) >= 2*w
        for back in (-2,-1,0):
            assert pulses[ix[0]+back*w]==pulses[ix[1]+back*w]
        assert pulses[ix+w].tolist()==[0,1]
        s0,s1 = row["windows"]
        assert minutes[0]-minutes[1] == (s0-s1)*w
        # Align each minute independently, without the training data loader.
        coords = [np.stack([signal[:,t+depth*w+np.array([-1,-w+w//2,-w-1])]
                            for t in ix],axis=1).astype(float) for depth in (0,1,2)]
        x,m,e = coords
        e = e[...,:2]
        valid0,validm,valide = [np.isfinite(a).all(axis=(1,2)) for a in (x,m,e)]
        usable = valid0 & validm & valide
        assert row["counts"]==[len(x),int(valid0.sum()),int((valid0&valide).sum()),int(usable.sum())]
        equal("source",stored[tag+"cell"],np.flatnonzero(usable))
        x,m,e = x[usable],m[usable],e[usable]
        for key,a in (("x",x),("mid",m),("end",e)):
            equal("source",stored[tag+key],a)
        contexts = []
        for h in (0,1):
            c = []
            for i in ix+w*h:
                lag = i-np.flatnonzero(pulses[:i])
                c.append([pulses[i],w/10.,pulses[i-w],min(60,lag.min())/30. if len(lag) else 2.,
                          np.exp(-lag/12.).sum()])
            ctx = np.broadcast_to(c,(len(x),2,5))
            equal("source",stored[tag+f"c{h+1}"],ctx)
            contexts.append(ctx)
        c1,c2 = contexts
        loc,scale = weights["center"],weights["scale"]
        z = (x-loc)/scale
        mid, mid_single = [step(z,c1,weights[k]) for k in ("joint","single")]
        for name, pred in (("joint",mid),("single",mid_single)):
            equal("weights",stored[tag+"predmid_"+name],pred[...,:2]*scale+loc)
        shifted = z + np.roll(mid-z,1,axis=0)
        shifted[...,2] = z[...,0]
        endpoints = {}
        for name,start,coef in (("joint",mid,"joint"),("single",mid_single,"single"),
                                ("restart",(m-loc)/scale,"joint"),("swap",shifted,"joint")):
            endpoints[name] = step(start,c2,weights[coef])[...,:2]*scale+loc
        f1 = design(z,c1)
        f = np.concatenate([f1,design(z,c2)[...,1:],c2[...,:1]*f1],axis=-1)
        endpoints["direct"] = (z[...,:1]+f@weights["direct"])*scale+loc
        response = e-x[...,:1]
        truth = response[:,1]-response[:,0]
        expected = {}
        for name,pred in endpoints.items():
            equal("weights",stored[tag+name],pred)
            branch = pred-x[...,:1]
            expected[name] = branch[:,1]-branch[:,0]
        mean = np.stack([weights[f"mean_{v}_{row['prefix']}"] for v in (5,10,15)])
        pred_mean = [np.interp(w,(5,10,15),mean[:,i]) for i in range(2)]
        expected["train_mean"] = np.broadcast_to(pred_mean,truth.shape)
        equal("weights",stored[tag+"train_mean"],expected["train_mean"])
        expected["zero"] = np.zeros_like(truth)
        scores = {k:{} for k in row["scores"]}
        for name,pred in expected.items():
            err = pred-truth
            scores["response_contrast"][name] = metric(err)
            scores["cell_heterogeneity"][name] = metric(err-err.mean(0))
        for name,pred in endpoints.items():
            err = pred-e
            scores["arm_endpoint"][name] = metric(err)
            scores["unadjusted_endpoint_contrast"][name] = metric(err[:,1]-err[:,0])
        for name,pred in (("joint",mid[...,:2]*scale+loc),("single",mid_single[...,:2]*scale+loc),
                          ("carry",x[...,:1])):
            scores["midpoint"][name] = metric(pred-m[...,:2])
        for group, vals in row["scores"].items():
            assert set(scores[group])==set(vals)
            for name,value in vals.items():
                equal("scores",value,scores[group][name])
        records.append((row,scores))
    assert len(records)==96
    groupings = [(records,report["all"])]
    for col in ("width","rep"):
        by = report["by_"+("repeat" if col=="rep" else col)]
        for k,package in by.items():
            groupings.append(([(r,s) for r,s in records if r[col]==int(k)],package))
    for rows,package in groupings:
        widths = sorted({row["width"] for row,_ in rows})
        for name, predictions in package.items():
            for method,value in predictions.items():
                scores = [np.mean([s[name][method] for r,s in rows if r["width"]==w]) for w in widths]
                equal("macro",np.mean(scores),value)
    result = dict(panel_count=len({r["panel"] for r,_ in records}), window_pairs=len(records),
                  panel_pair_track_rows=int(sum(r["counts"][3] for r,_ in records)),
                  eligible_by_start=int(sum(r["counts"][1] for r,_ in records)),
                  max_abs_error=maxima)
    (args.out/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for name in ("durations","first","second","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    check(parser.parse_args())
