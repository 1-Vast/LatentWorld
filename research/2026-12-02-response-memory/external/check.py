"""Matched terminal-input windows on independent MCF10A ERK repeats."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


STAGES = Path("/root/autodl-tmp/lcw_stages_20261202/research/2026-12-02-staged-world/sequence")
REUSE = Path("/root/autodl-tmp/lcw_state_reuse_20261202/pulses")
INPUTS = {"durations": (STAGES/"durations.npz", "359d1f6659a32e46202b1e5379ef3f75f85bec491d44b1844b50428805bda551"),
          "first": (REUSE/"panel.npz", "b8c5746420dd1aebc3c1f069fe589df624faa2e1ec94e5aec35bf50c17b49e91"),
          "second": (REUSE/"complement-panel.npz", "f7ba3a7259a8363528c485402f7273677f47be6db0d9f94fb01d37709b47ba19")}
STRENGTHS = (0., .25, 1., 4.)


def center_blocks(x, counts):
    return torch.cat([p-p.mean(dim=0) for p in x.split(counts)])


def fit(old, train, strength, location, scale):
    x, m, y, a, b = old.tensors(train, ("x","mid","end","c1","c2"), location, scale)
    counts = [len(s["x"]) for s in train]
    f = torch.cat((old.features(x,a), old.features(m,b)))
    delta = torch.cat((m[...,:2]-x[...,:1], y-m[...,:1]))
    w = old.fitted_ridge(f,delta).detach().contiguous().requires_grad_(True)
    optimizer = torch.optim.LBFGS([w],max_iter=100,tolerance_grad=1e-8,tolerance_change=1e-12,
                                  line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        first = old.transition(x,a,w)
        second = old.transition(first,b,w)[...,:2]
        error = second-y
        difference = error[:,1]-error[:,0]
        loss = ((f@w-delta).square().mean()+error.square().mean()+difference.square().mean()+
                strength*center_blocks(difference,counts).square().mean()+old.PENALTY*w.square().sum()/2)
        loss.backward()
        return loss
    optimizer.step(closure)
    # Direct model has the same four possible strengths for its residual loss.
    features, target = old.direct_features(x,a,b), y-x[...,:1]
    df,dy = features[:,1]-features[:,0],target[:,1]-target[:,0]
    fd = torch.cat((features.flatten(0,1),2**.5*df,(2*strength)**.5*center_blocks(df,counts)))
    yd = torch.cat((target.flatten(0,1),2**.5*dy,(2*strength)**.5*center_blocks(dy,counts)))
    direct = torch.linalg.solve(fd.T@fd+old.PENALTY*(2*len(x))*torch.eye(fd.shape[1]),fd.T@yd)
    return w.detach(),direct


def average(rows, metric):
    """Equal repeats, within repeat equal widths, within width equal observed windows."""
    reps = sorted({s["rep"] for s in rows})
    scores = []
    for rep in reps:
        group = [s for s in rows if s["rep"]==rep]
        widths = sorted({s["width"] for s in group})
        scores.append(np.mean([np.mean([s[metric] for s in group if s["width"]==w]) for w in widths]))
    return float(np.mean(scores))


def response(mid,b,w,origin,old):
    pred = old.transition(mid,b,w)[...,:2]-origin
    return pred[...,1,:]-pred[...,0,:]


def mid_from_change(anchor,change):
    left,delta = torch.broadcast_tensors(anchor,change)
    return torch.cat((left+delta,left[...,:1]),dim=-1)


def infer(old,s,params,location,scale):
    w,v = params
    x,m,y,a,b = old.tensors([s],("x","mid","end","c1","c2"),location,scale)
    anchor = x[...,:1]
    mid = old.transition(x,a,w)
    change = mid[...,:2]-anchor
    true = old.contrast(y,x)*scale
    direct_arm = old.direct_features(x,a,b)@v
    pred = {"staged":response(mid,b,w,anchor,old)*scale,"direct":(direct_arm[:,1]-direct_arm[:,0])*scale}
    return true,pred,(x,m,a,b,anchor,change,mid)


def unit_rmse(error):
    return float(error.square().mean(0).sqrt().mean())


def main(args):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    hashes = {}
    for label,(_,sha) in INPUTS.items():
        hashes[label] = hashlib.sha256(getattr(args,label).read_bytes()).hexdigest()
        if hashes[label] != sha:
            raise ValueError(f"unexpected raw source: {label}")
    spec=importlib.util.spec_from_file_location("erk_protocol",args.previous)
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    samples=old.panels(args)
    train=[s for s in samples if s["rep"] in (1,2)]
    dev=[s for s in samples if s["rep"]==3]
    test=[s for s in samples if s["rep"] in (4,5)]
    assert (len(train),len(dev),len(test))==(36,18,96)
    pooled = np.concatenate([s["x"] for s in train])
    loc,scale = pooled.mean().item(),pooled.std().item()
    starts = torch.as_tensor((pooled.reshape(-1,3)-loc)/scale)
    means = {}
    for width in (5,10,15):
        for pref in sorted({s["prefix"] for s in train}):
            vals=[old.contrast(s["end"],s["x"]) for s in train if (s["width"],s["prefix"])==(width,pref)]
            means[width,pref]=np.concatenate(vals).mean(0)
    models,development=[],[]
    for strength in STRENGTHS:
        model=fit(old,train,strength,loc,scale)
        models.append(model)
        rows=[]
        for s in dev:
            truth,pred,_=infer(old,s,model,loc,scale)
            rows.append(dict(rep=s["rep"],width=s["width"],**{k:unit_rmse(p-truth) for k,p in pred.items()}))
        development.append({"strength":strength,**{k:average(rows,k) for k in ("staged","direct")}})
    selected={k:min(range(len(models)),key=lambda i:development[i][k]) for k in ("staged","direct")}
    w,v = models[selected["staged"]][0],models[selected["direct"]][1]
    args.out.mkdir(parents=True,exist_ok=True)
    arrays,rows={},[]
    for s in test:
        truth,pred,context=infer(old,s,(w,v),loc,scale)
        x,m,a,b,anchor,change,mid=context
        pred["staged_zero_penalty"]=infer(old,s,models[0],loc,scale)[1]["staged"]
        pred["direct_zero_penalty"]=infer(old,s,models[0],loc,scale)[1]["direct"]
        pred["restart"]=response(m,b,w,anchor,old)*scale
        pred["no_update"]=response(mid_from_change(anchor,torch.zeros_like(change)),b,w,anchor,old)*scale
        # Condition a common first-step change on each window's actual schedule,
        # marginalizing the starting readings using training tracks only.
        common=[]
        for arm in (0,1):
            assert (a[:,arm]==a[:1,arm]).all()
            cc=a[0,arm].expand(len(starts),-1)
            common.append((old.transition(starts,cc,w)[...,:2]-starts[:,:1]).mean(0))
        common=torch.stack(common)
        pred["common_update"]=response(mid_from_change(anchor,common),b,w,anchor,old)*scale
        pred["mean"]=torch.as_tensor([np.interp(s["width"],[5,10,15],[means[t,s["prefix"]][j] for t in (5,10,15)])
                                      for j in range(2)]).expand_as(truth)
        pred["zero"]=torch.zeros_like(truth)
        key=f'{s["panel"]}_k{s["pair"]}'
        arrays[key+"_truth"]=truth.numpy()
        arrays[key+"_cell"]=s["cell"]
        scores={}
        for name,p in pred.items():
            scores[name]=unit_rmse(p-truth)
            arrays[key+"_"+name]=p.numpy()
        n=len(x)
        assert n>1
        mask=~torch.eye(n,dtype=torch.bool)
        c2=b[:,None].expand(n,n,-1,-1)
        for name,level,step_change in (("swap_update",anchor[:,None],change[None,:]),
                                      ("swap_start_level",anchor[None,:],change[:,None])):
            simulated=mid_from_change(level,step_change)
            values=response(simulated,c2,w,level,old)*scale
            # Subtract each supplied baseline before scoring to avoid an intercept
            # penalty for transplanting the other track's carried starting level.
            sq=(values-truth[:,None]).square()[mask].reshape(n,n-1,2).mean(1)
            scores[name]=float(sq.mean(0).sqrt().mean())
            arrays[key+"_"+name+"_mse"]=sq.numpy()
        scores["staged_within_window"]=unit_rmse((pred["staged"]-truth)-(pred["staged"]-truth).mean(0))
        scores["direct_within_window"]=unit_rmse((pred["direct"]-truth)-(pred["direct"]-truth).mean(0))
        scores["mean_within_window"]=unit_rmse(truth-truth.mean(0))
        rows.append(dict(panel=s["panel"],rep=s["rep"],width=s["width"],view=s["view"],pair=s["pair"],
                         minutes=s["minutes"],cells=n,prefix=s["prefix"],**scores))
    result=dict(input_sha256=hashes,prior_code_sha256=hashlib.sha256(args.previous.read_bytes()).hexdigest(),
                current_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                strengths=list(STRENGTHS), development=development,
                selected={k:STRENGTHS[i] for k,i in selected.items()}, rows=rows,
                macro={k:average(rows,k) for k in scores},
                by_repeat={r:{k:average([s for s in rows if s["rep"]==r],k) for k in scores} for r in (4,5)})
    old.write(args.out/"scores.json",result)
    np.savez_compressed(args.out/"predictions.npz",**arrays)
    np.savez_compressed(args.out/"weights.npz",location=loc,scale=scale,
                        **{f"{k}_{idx}":t.numpy() for idx,p in enumerate(models) for k,t in zip(("staged","direct"),p)})
    print(json.dumps(dict(selected=result["selected"],macro=result["macro"]),indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for label,(default,_) in INPUTS.items():
        parser.add_argument("--"+label,type=Path,default=default)
    parser.add_argument("--previous",type=Path,required=True,help="Released external/run.py supplying the window builder")
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
