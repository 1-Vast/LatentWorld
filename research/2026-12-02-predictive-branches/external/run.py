"""Two observed, same-track response windows with a matched input prefix."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


PATTERN = "1011010011110000101"
PAIRS = [(2, 5), (3, 9), (4, 12), (6, 17), (7, 13), (8, 16)]
PENALTY = 0.001
METHODS = ("joint", "single", "direct", "restart", "swap", "train_mean", "zero")


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def panels(args):
    result = []
    for view10, path in enumerate([args.durations, args.first, args.second]):
        with np.load(path, allow_pickle=False) as src:
            for name in sorted(k[:-2] for k in src.files if k.endswith("_y")):
                if view10:
                    w, r, v = 10, int(name[1:]), view10
                else:
                    w, r, v = [int(part[1:]) for part in name.split("_")]
                y, light, time, ids = [src[f"{name}_{k}"] for k in ("y", "light", "time", "track")]
                bits = np.array([int(c) for c in PATTERN])
                if v == 2:
                    bits = 1 - bits
                template = np.zeros(18*w+1, dtype=int)
                template[::w] = bits
                starts = [i for i in range(w+1, len(light)-19*w+1)
                          if np.array_equal(light[i:i+len(template)], template)]
                origin, = starts
                assert np.array_equal(np.diff(time), np.ones(len(time)-1))
                matches = [(i,j) for i in range(2,18) for j in range(i+2,18)
                           if np.array_equal(bits[i-2:i+1], bits[j-2:j+1]) and bits[i+1]!=bits[j+1]]
                assert matches == PAIRS
                for k, pair in enumerate(matches):
                    windows = sorted(pair, key=lambda s: bits[s+1])
                    anchor, middle, end, c1, c2 = [], [], [], [], []
                    for s in windows:
                        t = origin + s*w
                        offset = np.array([-1, -w+w//2, -w-1])
                        for seq, depth in [(anchor,0),(middle,1),(end,2)]:
                            seq.append(y[:,t+depth*w+offset].astype(float))
                        for ctx, minute in [(c1,t),(c2,t+w)]:
                            # All entries before minute were scheduled before this step.
                            before = np.flatnonzero(light[:minute])
                            age = minute-before[-1] if len(before) else 60
                            exposure = np.exp(-(minute-before)/12.).sum()
                            vec = [light[minute], w/10., light[minute-w], min(60, age)/30., exposure]
                            ctx.append(np.tile(vec, (len(ids),1)))
                    x, mid, target = [np.stack(a,axis=1) for a in (anchor,middle,end)]
                    n_start = np.isfinite(x).all(axis=(1,2))
                    n_mid = np.isfinite(mid).all(axis=(1,2))
                    n_end = np.isfinite(target[:,:,:2]).all(axis=(1,2))
                    keep = n_start & n_mid & n_end
                    assert keep.any()
                    code = int("".join(str(int(b)) for b in bits[pair[0]-2:pair[0]+1]), 2)
                    result.append(dict(panel=f"p{w}_r{r}_v{v}", width=w, rep=r, view=v, pair=k,
                                       prefix=code, windows=windows, minutes=[int(time[origin+s*w]) for s in windows],
                                       counts=[len(ids), int(n_start.sum()), int((n_start & n_end).sum()), int(keep.sum())],
                                       cell=np.flatnonzero(keep), x=x[keep], mid=mid[keep], end=target[keep,:,:2],
                                       c1=np.stack(c1,axis=1)[keep], c2=np.stack(c2,axis=1)[keep]))
    return result


def features(x, c):
    y,m,p = x.unbind(-1)
    a,w,prev,age,hist = c.unbind(-1)
    d, h = y-m, y-p
    return torch.stack([torch.ones_like(y),y,d,h,a,w,prev,age,hist,a*w,a*prev,a*age,
                        a*hist,w*d,w*h,a*y,a*d,a*h,torch.tanh(d)*h],dim=-1)


def direct_features(x, c1, c2):
    f = features(x,c1)
    b = c2[...,0:1]
    return torch.cat([f, features(x,c2)[...,1:], b*f], dim=-1)


def fitted_ridge(f, y, paired=False):
    if paired:
        df, dy = f[:,1]-f[:,0], y[:,1]-y[:,0]
        f = torch.cat([f.flatten(0,1), np.sqrt(2.)*df])
        y = torch.cat([y.flatten(0,1), np.sqrt(2.)*dy])
        denom = len(df)*2
    else:
        f, y = f.reshape(-1,f.shape[-1]), y.reshape(-1,2)
        denom = len(f)
    return torch.linalg.solve(f.T@f + PENALTY*denom*torch.eye(f.shape[-1]), f.T@y)


def transition(x,c,coef):
    next_y = x[...,:1] + features(x,c)@coef
    return torch.cat([next_y,x[...,:1]], dim=-1)


def contrast(end,x):
    response = end - x[...,:1]
    return response[:,1]-response[:,0]


def tensors(samples, keys, center, scale):
    arrays = [np.concatenate([s[k] for s in samples]) for k in keys]
    return [torch.as_tensor((a-center)/scale if k in ("x","mid","end") else a)
            for a,k in zip(arrays,keys)]


def fit(samples):
    start = np.concatenate([s["x"] for s in samples])
    center, scale = float(start.mean()), float(start.std())
    x,m,y,c1,c2 = tensors(samples, ("x","mid","end","c1","c2"), center, scale)
    f = torch.cat([features(x,c1),features(m,c2)])
    delta = torch.cat([m[...,:2]-x[...,:1],y-m[...,:1]])
    single = fitted_ridge(f,delta)
    joint = single.detach().clone(memory_format=torch.contiguous_format).requires_grad_(True)
    optim = torch.optim.LBFGS([joint], max_iter=100, tolerance_grad=1e-8, tolerance_change=1e-12,
                              line_search_fn="strong_wolfe")
    def objective():
        midpoint = transition(x,c1,joint)
        endpoint = transition(midpoint,c2,joint)[...,:2]
        return ((f@joint-delta).square().mean() + (endpoint-y).square().mean() +
                (contrast(endpoint,x)-contrast(y,x)).square().mean() + PENALTY*joint.square().sum()/2)
    def closure():
        optim.zero_grad()
        loss = objective()
        loss.backward()
        return loss
    before = objective().item()
    optim.step(closure)
    after = objective().item()
    assert after <= before
    direct = fitted_ridge(direct_features(x,c1,c2),y-x[...,:1],paired=True)
    means = {}
    for w in (5,10,15):
        for prefix in sorted({s["prefix"] for s in samples}):
            rows = [contrast(s["end"],s["x"]) for s in samples if s["width"]==w and s["prefix"]==prefix]
            means[w,prefix] = np.concatenate(rows).mean(axis=0)
    return single, joint.detach(), direct, center, scale, means, [before,after]


def predict(s, model):
    single, joint, direct, center, scale, means, _ = model
    x,m,c1,c2 = tensors([s], ("x","mid","c1","c2"), center, scale)
    mid = transition(x,c1,joint)
    mid_s = transition(x,c1,single)
    swapped = x + torch.roll(mid-x, 1, 0)
    swapped[...,2] = x[...,0]  # The lag carried from the start is already known.
    preds = dict(joint=transition(mid,c2,joint), single=transition(mid_s,c2,single),
                 restart=transition(m,c2,joint), swap=transition(swapped,c2,joint),
                 direct=x[...,:1]+direct_features(x,c1,c2)@direct)
    raw = {k: (p[...,:2].numpy()*scale+center) for k,p in preds.items()}
    values = {k: contrast(p,s["x"]) for k,p in raw.items()}
    interp = [np.interp(s["width"], [5,10,15], [means[w,s["prefix"]][i] for w in (5,10,15)])
              for i in range(2)]
    values["train_mean"] = np.broadcast_to(interp, values["joint"].shape)
    values["zero"] = np.zeros_like(values["joint"])
    return raw, values, mid[...,:2].numpy()*scale+center, mid_s[...,:2].numpy()*scale+center


def rmse(diff):
    return float(np.sqrt(np.mean(diff**2, axis=0)).mean())


def summarize(rows):
    cols = rows[0]["scores"]
    def macro(metric,subset):
        return {m:float(np.mean([np.mean([s["scores"][metric][m] for s in subset if s["width"]==w])
                                for w in sorted({z["width"] for z in subset})])) for m in cols[metric]}
    return {k:macro(k,rows) for k in cols}


def main(args):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    samples = panels(args)
    train = [s for s in samples if s["rep"]<=3]
    test = [s for s in samples if s["rep"]>=4]
    assert len(train)==54 and len(test)==96 and all(s["view"]==1 and s["width"] in (5,10,15) for s in train)
    model = fit(train)
    single,joint,direct,center,scale,means,loss = model
    np.savez_compressed(args.out/"weights.npz",single=single.numpy(),joint=joint.numpy(),direct=direct.numpy(),
                        center=center,scale=scale,**{f"mean_{w}_{p}":a for (w,p),a in means.items()})
    arrays, records = {}, []
    for s in test:
        raw, values, mid, mid_s = predict(s,model)
        obs = contrast(s["end"],s["x"])
        key = f'{s["panel"]}_k{s["pair"]}'
        initial_diff = s["x"][:,1,:1]-s["x"][:,0,:1]
        scores = {"response_contrast":{}, "cell_heterogeneity":{}, "unadjusted_endpoint_contrast":{},
                  "midpoint":{}, "arm_endpoint":{}}
        for k, val in values.items():
            error = val-obs
            scores["response_contrast"][k] = rmse(error)
            scores["cell_heterogeneity"][k] = rmse(error-error.mean(0))
            if k in raw:
                arm_err = raw[k]-s["end"]
                scores["arm_endpoint"][k] = rmse(arm_err.reshape(-1,2))
                scores["unadjusted_endpoint_contrast"][k] = rmse(raw[k][:,1]-raw[k][:,0]-(obs+initial_diff))
        for name,pred in (("joint",mid),("single",mid_s),("carry",np.broadcast_to(s["x"][...,:1],mid.shape))):
            scores["midpoint"][name] = rmse((pred-s["mid"][...,:2]).reshape(-1,2))
        records.append({**{k:s[k] for k in ("panel","width","rep","view","pair","prefix","windows","minutes","counts")},
                        "scores":scores})
        arr = {"x":s["x"],"mid":s["mid"],"end":s["end"],"cell":s["cell"],"c1":s["c1"],"c2":s["c2"],
               "predmid_joint":mid,"predmid_single":mid_s,"train_mean":values["train_mean"],**raw}
        arrays.update({key+"_"+k:v for k,v in arr.items()})
    np.savez_compressed(args.out/"predictions.npz",**arrays)
    result = dict(doi="10.5281/zenodo.7808385",torch_version=torch.__version__, train_loss=loss,
                  input_sha256={key:hashlib.sha256(getattr(args,key).read_bytes()).hexdigest() for key in ("durations","first","second")},
                  split={key:sorted({s["panel"] for s in group}) for key,group in (("train",train),("test",test))},
                  all=summarize(records),
                  by_width={w:summarize([s for s in records if s["width"]==w]) for w in sorted({s["width"] for s in records})},
                  by_repeat={r:summarize([s for s in records if s["rep"]==r]) for r in (4,5)}, records=records)
    write(args.out/"scores.json",result)
    print(json.dumps(result["all"], indent=2), flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for name in ("durations","first","second","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    main(parser.parse_args())
