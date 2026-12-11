"""A fixed-panel trajectory supervision curve using the shared research API."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ARCHIVE = Path("/root/autodl-tmp/lcw_nativebranch_20261204.ep0kPF")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ARCHIVE))
from experiment import CONFIG, advance, duplicate, evaluate, prep, read, state, step, tens
from branch_world import branch_losses, build_world

MODELS = {"state": ("native", False, False), "bps": ("native", True, False),
          "sso": ("lowrank", False, False), "both": ("lowrank", True, False),
          "direct": ("native", False, True)}


def budget_ids(data, fold, budget):
    train = np.flatnonzero(data["fold"] != fold)
    d4 = train[(data["count"][train,1:3] > 0).all(1)]
    full = train[(data["count"][train] > 0).all(1)]
    def key(i):
        return hashlib.sha256(("trajectory-v1/" + str(data["ids"][i])).encode()).digest()
    return train, d4, np.array(sorted(full, key=key)[:budget],dtype=int)


def make_world(fold, seed, name):
    operator, _, _ = MODELS[name]
    torch.manual_seed(seed+20261204)
    w = build_world(CONFIG, operator=operator).cuda()
    base = torch.load(ARCHIVE / "artifacts" / f"init-{fold}-{seed}.pt",weights_only=True)
    missing, extra = w.load_state_dict(base["weights"],strict=False)
    assert not extra and all(k.startswith("transition.extra.") for k in missing)
    assert bool(missing) == (operator=="lowrank")
    return w


def observation_loss(pred, target, bps):
    obj,_ = branch_losses(pred,target)
    if bps:
        return obj["state"] + .5*(obj["branch"] + obj["interaction"])
    return obj["state"]


def fit(fold, seed, budget, name, data, xs, center, scale, out, poison):
    train, d4, d6 = budget_ids(data,fold,budget)
    w = make_world(fold,seed,name)
    _, bps, direct = MODELS[name]
    target = data["target"].astype(np.float32).copy()
    if poison:
        # Preserve the permitted training observations only.
        rng = np.random.default_rng(873)
        hidden = np.setdiff1d(np.arange(len(target)), d6)
        target[hidden,3:5] = rng.normal(300.,10.,size=target[hidden,3:5].shape)
        test = np.flatnonzero(data["fold"] == fold)
        target[test,1:3] = rng.normal(-300.,10.,size=target[test,1:3].shape)
    z4 = tens(target[d4,1:3])
    z6 = tens(target[d6,3:5])
    i4 = np.searchsorted(train,d4)
    i6 = np.searchsorted(train,d6)
    opt = torch.optim.AdamW(itertools.chain(w.encoder.parameters(),w.decoder.parameters(),
                                             w.transition.parameters()),lr=.001)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        src=duplicate(state(w,xs[0],train))
        mid=step(w,src,1,48.)
        loss=.5*observation_loss(read(w,mid,center,scale)[i4],z4,bps)
        if len(d6):
            end=step(w,src,1,96.) if direct else step(w,mid,2,48.)
            loss=loss + .5*observation_loss(read(w,end,center,scale)[i6],z6,bps)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(w.parameters(),2.)
        opt.step()
    tag=f"{fold}-{seed}-{budget}-{name}"
    torch.save(w.state_dict(),out/(tag+".pt"))
    w.eval()
    evaluate(w,data,xs,fold,center,scale,direct,out/(tag+".npz"))
    if not budget and not direct:
        test=np.flatnonzero(data["fold"]==fold)
        with torch.no_grad():
            _,mid,_,_,_=advance(w,xs[0],test,center,scale,False)
            alt=read(w,step(w,mid,1,48.),center,scale).cpu().numpy()
        np.save(out/(tag+"-reapply.npy"),alt)
    print(json.dumps({"tag":tag,"d2":len(train),"d4":len(d4),"allowed_d6":d6.tolist(),
                      "final_train_loss":float(loss.detach()),"poison":poison}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folds",type=int,nargs="+",default=range(5))
    p.add_argument("--seeds",type=int,nargs="+",default=[71,103])
    p.add_argument("--budgets",type=int,nargs="+",default=[0,4,12])
    p.add_argument("--models",nargs="+",default=list(MODELS),choices=MODELS)
    p.add_argument("--poison",action="store_true")
    args=p.parse_args()
    os.chdir(ARCHIVE)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    out=HERE/("poison" if args.poison else "artifacts")
    out.mkdir(exist_ok=True)
    for f in args.folds:
        data,x,c,s=prep(f)
        for b,seed,name in itertools.product(args.budgets,args.seeds,args.models):
            fit(f,seed,b,name,data,x,c,s,out,args.poison)
