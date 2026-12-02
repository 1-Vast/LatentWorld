"""Test persistent origin trends in recursive ERK reporter forecasting."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


RAW = {"durations": ("/root/autodl-tmp/lcw_stages_20261202/research/2026-12-02-staged-world/sequence/durations.npz",
                     "359d1f6659a32e46202b1e5379ef3f75f85bec491d44b1844b50428805bda551"),
       "first": ("/root/autodl-tmp/lcw_state_reuse_20261202/pulses/panel.npz",
                 "b8c5746420dd1aebc3c1f069fe589df624faa2e1ec94e5aec35bf50c17b49e91"),
       "second": ("/root/autodl-tmp/lcw_state_reuse_20261202/pulses/complement-panel.npz",
                  "f7ba3a7259a8363528c485402f7273677f47be6db0d9f94fb01d37709b47ba19")}
PRIOR_HASH = "38e34502250142194b8497b9bafb465927bfa7aca6cdc0719c7abc96d1deca7d"
PENALTIES = (0.00025, 0.001, 0.004)
MODES = ("one", "three", "carry")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def import_previous(path):
    # The archived Windows checkout and the Linux training copy use different line endings.
    source = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != PRIOR_HASH:
        raise ValueError("wrong window builder")
    spec = importlib.util.spec_from_file_location("erk_windows", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initial_state(z, mode):
    if mode == "one":
        z = z[..., :1].expand_as(z)
    memory = z[..., :-1] - z[..., 1:] if mode == "carry" else None
    return z, memory


def basis(old, z, memory, schedule):
    dynamic = old.features(z, schedule)
    if memory is None:
        return dynamic
    return torch.cat([dynamic, memory, memory * schedule[..., :1], memory * schedule[..., 1:2]], -1)


def step(old, state, schedule, weight):
    z, memory = state
    anchor = z[..., :1]
    change = basis(old, z, memory, schedule) @ weight
    return torch.cat([anchor + change, anchor], -1), memory


def centered(v, groups):
    return torch.cat([a - a.mean(0) for a in v.split(groups)])


def ridge(f, target, regularization):
    return torch.linalg.solve(f.T @ f + regularization * torch.eye(f.shape[1]), f.T @ target)


def train(old, tensors, sizes, mode, penalty):
    x, m, y, a, b = tensors
    x, memory = initial_state(x, mode)
    f = torch.cat([basis(old, x, memory, a), basis(old, m, memory, b)]).flatten(0, 1)
    delta = torch.cat([m[..., :2]-x[..., :1], y-m[..., :1]]).flatten(0, 1)
    w = ridge(f, delta, penalty*len(f)).detach().contiguous().requires_grad_(True)
    optimizer = torch.optim.LBFGS([w], max_iter=100, tolerance_grad=1e-8, tolerance_change=1e-12,
                                  line_search_fn="strong_wolfe")
    def evaluate():
        optimizer.zero_grad()
        zmid = step(old, (x, memory), a, w)
        znext, _ = step(old, zmid, b, w)
        residual = znext[..., :2] - y
        branch = residual[:, 1] - residual[:, 0]
        objective = ((f@w-delta).square().mean() + residual.square().mean() + branch.square().mean()
                     + 4*centered(branch, sizes).square().mean() + penalty*w.square().sum()/2)
        objective.backward()
        return objective
    optimizer.step(evaluate)
    v = None
    if mode != "carry":
        d = old.direct_features(x, a, b)
        target = y-x[..., :1]
        dt, dy = d[:, 1]-d[:, 0], target[:, 1]-target[:, 0]
        f = torch.cat([d.flatten(0, 1), 2**.5*dt, 8**.5*centered(dt, sizes)])
        targ = torch.cat([target.flatten(0, 1), 2**.5*dy, 8**.5*centered(dy, sizes)])
        v = ridge(f, targ, penalty*2*len(x))
    return w.detach(), v


def branch(old, mid, b, w, anchor):
    endpoint, _ = step(old, mid, b, w)
    response = endpoint[..., :2] - anchor
    return response[..., 1, :] - response[..., 0, :]


def score(error):
    return float(error.square().mean(0).sqrt().mean())


def average(rows, metric):
    if not rows:
        raise ValueError("empty score group")
    reps = sorted({r["rep"] for r in rows})
    def in_repeat(sub):
        return np.mean([np.mean([r[metric] for r in sub if r["width"]==w])
                        for w in sorted({r["width"] for r in sub})])
    return float(np.mean([in_repeat([s for s in rows if s["rep"]==r]) for r in reps]))


def main(args):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    for k, (_, expected) in RAW.items():
        if digest(getattr(args,k)) != expected:
            raise ValueError(f"wrong time series input: {k}")
    old = import_previous(args.previous)
    all_samples = old.panels(args)
    tr, dv, te = [[s for s in all_samples if s["rep"] in group] for group in ((1,2),(3,),(4,5))]
    assert [len(tr),len(dv),len(te)] == [36,18,96]
    start = np.concatenate([s["x"] for s in tr])
    location, scale = float(start.mean()), float(start.std())
    as_tensor = lambda samples: old.tensors(samples, ("x","mid","end","c1","c2"),location,scale)
    pooled, sizes = as_tensor(tr), [len(s["x"]) for s in tr]
    coef, dev = {}, []
    for idx, penalty in enumerate(PENALTIES):
        for mode in MODES:
            w, v = train(old, pooled, sizes, mode, penalty)
            coef[f"{mode}_{idx}"] = w
            if v is not None:
                coef[f"direct_{mode}_{idx}"] = v
        rows = []
        for s in dv:
            x,_,y,a,b = as_tensor([s])
            truth = old.contrast(y,x)*scale
            row = dict(rep=s["rep"], width=s["width"])
            for mode in MODES:
                z, memory = initial_state(x, mode)
                w = coef[f"{mode}_{idx}"]
                mid = step(old, (z,memory), a, w)
                row[mode] = score(branch(old,mid,b,w,z[..., :1])*scale-truth)
                if mode != "carry":
                    d = old.direct_features(z,a,b)@coef[f"direct_{mode}_{idx}"]
                    row["direct_"+mode] = score((d[:,1]-d[:,0])*scale-truth)
            rows.append(row)
        dev.append({k:average(rows,k) for k in rows[0] if k not in ("width","rep")})
    chosen = {k:min(range(len(PENALTIES)), key=lambda i:dev[i][k]) for k in dev[0]}
    args.out.mkdir(parents=True,exist_ok=True)
    old.write(args.out/"selection.json",dict(penalties=PENALTIES,development=dev,indices=chosen))
    np.savez_compressed(args.out/"weights.npz",location=location,scale=scale,
                        **{key:value.numpy() for key,value in coef.items()})
    means={}
    for width in (5,10,15):
        for prefix in {s["prefix"] for s in tr}:
            vals=[old.contrast(s["end"],s["x"]) for s in tr if (s["width"],s["prefix"])==(width,prefix)]
            means[width,prefix]=np.concatenate(vals).mean(0)
    arrays, records={}, []
    for s in te:
        x,m,y,a,b=as_tensor([s])
        n=len(x)
        anchor=x[..., :1]
        truth=old.contrast(y,x)*scale
        preds, swaps={}, {}
        for mode in MODES:
            z,memory=initial_state(x,mode)
            w=coef[f"{mode}_{chosen[mode]}"]
            mid=step(old,(z,memory),a,w)
            preds[mode]=branch(old,mid,b,w,anchor)*scale
            if mode != "carry":
                label="direct_"+mode
                d=old.direct_features(z,a,b)@coef[f"{label}_{chosen[label]}"]
                preds[label]=(d[:,1]-d[:,0])*scale
            if mode=="carry":
                preds["restart"]=branch(old,(m,memory),b,w,anchor)*scale
                change=mid[0][..., :2]-anchor
                preds["no_update"]=branch(old,(torch.cat([anchor.expand_as(change),anchor],-1),memory),b,w,anchor)*scale
                sums={k:torch.zeros_like(truth) for k in ("swap_update","swap_memory")}
                for shift in range(1,n):
                    other=change.roll(shift,0)
                    mixed=torch.cat([anchor+other,anchor],-1)
                    p=branch(old,(mixed,memory),b,w,anchor)*scale
                    sums["swap_update"]+=(p-truth).square()
                    p=branch(old,(mid[0],memory.roll(shift,0)),b,w,anchor)*scale
                    sums["swap_memory"]+=(p-truth).square()
                swaps={k:v/(n-1) for k,v in sums.items()}
        group_mean=[np.interp(s["width"],[5,10,15],[means[w,s["prefix"]][j] for w in (5,10,15)]) for j in range(2)]
        preds["mean"]=torch.tensor(group_mean).expand_as(truth)
        scores={k:score(pred-truth) for k,pred in preds.items()}
        scores.update({k:float(v.mean(0).sqrt().mean()) for k,v in swaps.items()})
        tag=f'{s["panel"]}_k{s["pair"]}_'
        arrays[tag+"truth"]=truth.numpy()
        for k,v in preds.items():
            arrays[tag+k]=v.numpy()
        for k,v in swaps.items():
            arrays[tag+k+"_mse"]=v.numpy()
        records.append(dict(panel=s["panel"],rep=s["rep"],width=s["width"],pair=s["pair"],n=n,**scores))
    metrics=list(scores)
    summarize=lambda rows: {k:average(rows,k) for k in metrics}
    result=dict(raw_sha256={k:v[1] for k,v in RAW.items()},prior_sha256=PRIOR_HASH,
                predictor_sha256=digest(__file__),development=dev,chosen={k:PENALTIES[i] for k,i in chosen.items()},
                macro=summarize(records),by_repeat={r:summarize([s for s in records if s["rep"]==r]) for r in (4,5)},
                by_width={w:summarize([s for s in records if s["width"]==w]) for w in sorted({s["width"] for s in te})},
                records=records)
    old.write(args.out/"scores.json",result)
    np.savez_compressed(args.out/"predictions.npz",**arrays)
    print(json.dumps({k:result[k] for k in ("chosen","macro","by_repeat")},indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k,(path,_) in RAW.items():
        parser.add_argument("--"+k,type=Path,default=Path(path))
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
