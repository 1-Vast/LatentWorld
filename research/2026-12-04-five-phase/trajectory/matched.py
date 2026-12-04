"""Fix every observed label; change which second steps start from predicted state."""
import argparse
import itertools
import json
import os

import numpy as np
import torch

from train import (ARCHIVE, HERE, MODELS, advance, budget_ids, duplicate, evaluate,
                   make_world, observation_loss, prep, read, state, step, tens)


def fit(data,xs,center,scale,fold,seed,budget,model,out):
    train,d4,all_ids=budget_ids(data,fold,12)
    chosen=budget_ids(data,fold,budget)[2]
    actual=all_ids[~np.isin(all_ids,chosen)]
    target=tens(data["target"].astype("float32"))
    w=make_world(fold,seed,model)
    opt=torch.optim.AdamW(itertools.chain(w.encoder.parameters(), w.decoder.parameters(),
                                          w.transition.parameters()),lr=.001)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        origin=duplicate(state(w,xs[0],train))
        mid=step(w,origin,1,48.)
        first=read(w,mid,center,scale)[np.searchsorted(train,d4)]
        # All twelve training clones are scored together after the input route is selected.
        pred=read(w,step(w,mid,2,48.),center,scale)[np.searchsorted(train,all_ids)]
        observed=[]
        for arm in (0,1):
            st=duplicate(state(w,xs[arm+1],actual))
            observed.append(read(w,step(w,st,2,48.),center,scale)[:,arm])
        fused=pred.index_copy(0,tens(np.flatnonzero(np.isin(all_ids,actual))),
                               torch.stack(observed,dim=1))
        bps=MODELS[model][1]
        loss=.5*(observation_loss(first,target[d4,1:3],bps)
                 +observation_loss(fused,target[all_ids,3:5],bps))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(w.parameters(),2.)
        opt.step()
    w.eval()
    tag=f"{fold}-{seed}-{budget}-{model}"
    torch.save(w.state_dict(),out/(tag+".pt"))
    evaluate(w,data,xs,fold,center,scale,False,out/(tag+".npz"))
    print(json.dumps(dict(tag=tag,observed_d4_inputs=len(actual),predicted_d4_inputs=len(chosen),
                          d6_supervised=len(all_ids),train_loss=float(loss.detach()))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folds",type=int,nargs="+",default=range(5))
    p.add_argument("--seeds",type=int,nargs="+",default=[71,103])
    p.add_argument("--budgets",type=int,nargs="+",default=[0,4])
    p.add_argument("--models",nargs="+",default=["state","both"])
    args=p.parse_args()
    os.chdir(ARCHIVE)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    out=HERE/"matched"
    out.mkdir(exist_ok=True)
    for fold in args.folds:
        data,xs,center,scale=prep(fold)
        for seed,budget,name in itertools.product(args.seeds,args.budgets,args.models):
            fit(data,xs,center,scale,fold,seed,budget,name,out)
