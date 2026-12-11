"""Hold the predicted input fixed and isolate gradient flow across step one."""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

from train import (ARCHIVE, HERE, advance, budget_ids, duplicate, evaluate, make_world,
                   observation_loss, prep, read, state, step, tens)
from score import clone_interval, interaction_bootstrap


def train(only_test=False):
    out=HERE/("detach-poison" if only_test else "detached")
    out.mkdir(exist_ok=True)
    os.chdir(ARCHIVE)
    for f in ([0] if only_test else range(5)):
        d,xs,c,s=prep(f)
        tr,d4,d6=budget_ids(d,f,12)
        target=d["target"].astype("float32").copy()
        if only_test:
            rng=np.random.default_rng(873)
            hidden=np.setdiff1d(np.arange(len(target)),d6)
            target[hidden,3:5]=rng.normal(300,10,size=target[hidden,3:5].shape)
            test=np.flatnonzero(d["fold"]==f)
            target[test,1:3]=rng.normal(-300,10,size=target[test,1:3].shape)
        t4,t6=tens(target[d4,1:3]),tens(target[d6,3:5])
        for seed in ([71] if only_test else (71,103)):
            w=make_world(f,seed,"state")
            opt=torch.optim.AdamW(itertools.chain(w.encoder.parameters(),w.decoder.parameters(),
                                                  w.transition.parameters()),lr=.001)
            for i in range(100):
                opt.zero_grad(set_to_none=True)
                z=duplicate(state(w,xs[0],tr))
                m=step(w,z,1,48.)
                g4=observation_loss(read(w,m,c,s)[np.searchsorted(tr,d4)],t4,False)
                detached={k:v.detach() for k,v in m.items()}
                e=step(w,detached,2,48.)
                g6=observation_loss(read(w,e,c,s)[np.searchsorted(tr,d6)],t6,False)
                if i==0:
                    params=[p for p in w.transition.parameters() if p.requires_grad]
                    grads=torch.autograd.grad(g6,[m["z"],*params],retain_graph=True,allow_unused=True)
                    assert grads[0] is None
                    transition_norm=sum(float(g.square().sum()) for g in grads[1:] if g is not None)**.5
                    assert transition_norm>0
                loss=.5*(g4+g6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(w.parameters(),2.)
                opt.step()
            tag=f"{f}-{seed}"
            w.eval()
            torch.save(w.state_dict(),out/(tag+".pt"))
            evaluate(w,d,xs,f,c,s,False,out/(tag+".npz"))
            print(json.dumps(dict(tag=tag,initial_d6_to_transition_norm=transition_norm,
                                  d6_to_first_state=None,poison=only_test)),flush=True)


def score():
    sys.path.insert(0,str(HERE))
    from verify import score_arrays
    import branch_world_final
    from train import CONFIG
    os.chdir(ARCHIVE)
    curves={}
    max_replay=0
    for f in range(5):
        d,xs,c,s=prep(f)
        te=np.flatnonzero(d["fold"]==f)
        keep=np.flatnonzero((d["count"][te,3:5]>0).all(1))
        truth=d["target"][te[keep],3:5].astype("float64")
        for seed in (71,103):
            tag=f"{f}-{seed}"
            w=branch_world_final.build_world(CONFIG).cuda()
            w.load_state_dict(torch.load(HERE/"detached"/(tag+".pt"),weights_only=True))
            w.eval()
            with torch.no_grad():
                *_,m,e=advance(w,xs[0],te,c,s,False)
            paths={"measured":HERE/"matched"/(tag+"-0-state.npz"),
                   "detached":HERE/"detached"/(tag+".npz"),
                   "full":HERE/"artifacts"/(tag+"-12-state.npz")}
            for name,path in paths.items():
                with np.load(path) as a:
                    if name=="detached":
                        max_replay=max(max_replay,float(np.max(abs(a["end"]-e.cpu().numpy()))),
                                       float(np.max(abs(a["mid"]-m.cpu().numpy()))))
                    curves[f,seed,name]=score_arrays(a["end"][keep].astype("float64"),truth)
                    skip=score_arrays(a["skip_mean"][keep].astype("float64"),truth)
                    curves[f,seed,name]["skip"]=skip["branch"]
                    swap=a["swap"][keep][:,keep].astype("float64")
                    wrong=np.sqrt(np.mean(((swap[:,:,0]-swap[:,:,1])-(truth[:,0]-truth[:,1])[:,None])**2,axis=2))
                    np.fill_diagonal(wrong,np.nan)
                    curves[f,seed,name]["swap"]=np.nanmean(wrong,axis=1)
    assert max_replay<5e-6
    means={m:{k:float(np.mean(np.concatenate([.5*(curves[f,71,m][k]+curves[f,103,m][k])
                      for f in range(5)]))) for k in ("branch","interaction","skip","swap")}
           for m in ("measured","detached","full")}
    pairs={}
    for a,b in [("detached","measured"),("full","detached")]:
        bymetric={}
        for k in ("branch","interaction"):
            ds=[np.mean([curves[f,s,a][k]-curves[f,s,b][k] for s in (71,103)],axis=0) for f in range(5)]
            obj=clone_interval(np.concatenate(ds))
            if k=="interaction":
                mats={f:{"diff":np.mean([curves[f,s,a]["pair_matrix"]-curves[f,s,b]["pair_matrix"]
                            for s in (71,103)],axis=0)} for f in range(5)}
                obj["ci95"]=interaction_bootstrap(mats,"diff")
            obj["fold_means"]=[float(v.mean()) for v in ds]
            bymetric[k]=obj
        pairs[a+" minus "+b]=bymetric
    with np.load(HERE/"detached"/"0-71.npz") as a,np.load(HERE/"detach-poison"/"0-71.npz") as b:
        poison=float(np.max(abs(a["end"]-b["end"])))
    assert poison==0
    rec=dict(metrics=means,paired=pairs,replayed=10,max_abs_replay=max_replay,max_abs_holdout_substitution=poison)
    (HERE/"detach.json").write_text(json.dumps(rec,indent=2,allow_nan=False))
    print(json.dumps(means),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--poison",action="store_true")
    p.add_argument("--score",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.score:score()
    else:train(args.poison)
