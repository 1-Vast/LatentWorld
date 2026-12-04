"""Run production representation training and Stage 1B with one loss ablated."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.world import training
from src.world.config import WorldConfig
from src.world.data import Archive, GeneStats
from src.world.model import decoded_rna_mean
from src.world.trajectory import fit_transition, load_stepper, paths
from src.world.path_batch import advance


SEEDS = (71,103,137)
FOLDS = range(5)
STUDIES = ("cuomo","jerber")
ARMS = ("reconstruct","ema")


def pretrain(dataset, save, seed, arm, device, trace=None):
    config = training.TrainConfig(steps=300,batch=16,cap=24,seed=seed,device=device,eval_every=300,
                                  lr=.0003,spatial_mode="off",structure_weight=0.)
    world = WorldConfig.small(128)
    original = training.representation_objective

    def hash_mask(_module, inputs):
        if len(inputs) == 3:
            for value in inputs:
                trace.update(value.detach().cpu().numpy().tobytes())

    def objective(model, source, cfg):
        hook = None if trace is None else model.encoder.register_forward_pre_hook(hash_mask)
        try:
            loss, metrics = original(model,source,cfg)
        finally:
            if hook is not None:
                hook.remove()
        if arm == "reconstruct":
            loss = loss - metrics["jepa"]
        return loss,metrics

    with patch.object(training,"representation_objective",objective):
        history = training.pretrain(dataset,save,config,world_config=world)
    return history[-1]


def populations(panel):
    return (panel["draw"] * panel["keep"][...,None]).sum(axis=2,dtype=np.float64) / panel["keep"].sum(axis=2)[...,None]


def group_scores(pred, truth, groups, *, squared=False):
    error = np.mean(np.square(np.asarray(pred,dtype=np.float64) - truth),axis=-1)
    if not squared:
        error = np.sqrt(error)
    return {str(gr): error[groups==gr].mean(axis=0).tolist() for gr in sorted(set(groups))}


def ridge(x, y, tr, va, te, group):
    alphas = [1e-5,1e-4,.001,.01,.1,1.,10.,100.]
    c, sd = x[tr].mean(0), x[tr].std(0)
    z = (x-c) / np.where(sd>1e-5,sd,1.)
    kernel = z @ z[tr].T / z.shape[1]
    out, penalty = [], []
    for h in range(y.shape[1]):
        obs = y[tr,h]
        fits = []
        for alpha in alphas:
            coef=np.linalg.solve(kernel[tr]+alpha*np.eye(len(tr)),obs-obs.mean(0))
            val=kernel[va]@coef+obs.mean(0)
            score=np.mean(list(group_scores(val,y[va,h],group[va]).values()))
            fits.append((float(score),alpha,coef))
        _,alpha,coef=min(fits,key=lambda choice:choice[0])
        out.append(kernel[te]@coef+obs.mean(0))
        penalty.append(alpha)
    return np.stack(out,axis=1),penalty


def origin_latents(world, stats, panel, device):
    chunks=[]
    for x, valid in zip(np.array_split(panel["draw"][:,0],8),np.array_split(panel["keep"][:,0],8)):
        values=torch.as_tensor(x,device=device)
        v=torch.as_tensor(valid,device=device)
        obs=v[...,None].expand_as(values)
        z=stats.transform(values,obs)
        state=world.initial_state(dict(x=z,valid=v,observed=obs))
        chunks.append(world.state_mean(state).cpu().numpy())
    return np.concatenate(chunks).astype(np.float64)


@torch.inference_mode()
def predictions(archive, model, stats, device):
    rows=np.stack(paths(archive,"test"))
    a=archive.batch(rows[:,0],stats,device,24)
    b=archive.batch(rows[:,1],stats,device,24)
    world=model.world
    start=world.initial_state(a["source"])
    middle=advance(model,start,a,"pretreatment")
    end=advance(model,middle,b,"pretreatment")
    restart=advance(model,world.initial_state(b["source"]),b,"pretreatment")

    def decode(state):
        return stats.inverse(decoded_rna_mean(world,state)).detach().cpu().numpy()

    return dict(open=np.stack([decode(middle),decode(end)],axis=1),restart=decode(restart),origin=decode(start))


def fit_fold(data,out,study,fold,seed,arm,device):
    parent=out/f"static-{seed}-{arm}.pt"
    endpoint=out/f"{study}-{fold}-{seed}-{arm}.pt"
    p=data/f"{study}-{fold}.npz"
    cfg=training.TrainConfig(steps=160,batch=12,cap=24,seed=seed,device=device,
                             eval_every=40,lr=.001,spatial_mode="off")
    if not endpoint.exists():
        history=fit_transition(p,parent,endpoint,cfg,horizon=2,path_batching="group")
        print(study,fold,seed,arm,history[-1],flush=True)
    base=training.read(parent,device)
    model, checkpoint, stats=load_stepper(endpoint,device)
    assert checkpoint["parent_hash"]==training.file_hash(parent)
    updated=[k for k,w in checkpoint["world_state"].items() if not torch.equal(w,base["world_state"][k])]
    assert updated and all(k.startswith("transition.drift_") or k=="transition.protocol_weights" for k in updated)
    panel=dict(np.load(data/f"{study}.npz",allow_pickle=False))
    tr,va,te=(panel[f"{split}_{fold}"] for split in ("train","val","test"))
    ar=Archive(p,"endpoint")
    expected=[f"{study}/{panel['donor'][i]}/{panel['culture'][i]}" for i in te]
    assert [ar.data["trajectory_id"][edge[0]] for edge in paths(ar,"test")]==expected
    obs=populations(panel)
    with torch.inference_mode():
        pred=predictions(ar,model,stats,device)
        features=origin_latents(model.world,stats,panel,device)
    latent,latent_alpha=ridge(features,obs[:,1:],tr,va,te,panel["culture"])
    direct,direct_alpha=ridge(obs[:,0],obs[:,1:],tr,va,te,panel["culture"])
    np.savez_compressed(endpoint.with_suffix(".npz"),**pred,latent_direct=latent,rna_direct=direct,
                        persistence=np.repeat(obs[te,:1],2,axis=1),
                        common=np.broadcast_to(obs[tr,1:].mean(0),pred["open"].shape),
                        observed=panel["full"][te,1:], selected=obs[te,1:],
                        origin_observed=panel["full"][te,0],test_indices=te,
                        genes=panel["genes"],culture=panel["culture"][te],donor=panel["donor"][te])
    endpoint.with_suffix(".json").write_text(json.dumps(dict(
        checkpoint_hash=training.file_hash(endpoint),parent_hash=checkpoint["parent_hash"],
        updated=updated,latent_alpha=latent_alpha,direct_alpha=direct_alpha),indent=2))


def main(data,out,device,only):
    if device=="cpu":
        torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        for arm in ARMS:
            parent=out/f"static-{seed}-{arm}.pt"
            if only in ("all","static") and not parent.exists():
                metrics=pretrain(data/"static.npz",parent,seed,arm,device)
                print("static",seed,arm,metrics,flush=True)
            if only in ("all","trajectory"):
                for study in STUDIES:
                    for fold in FOLDS:
                        destination=out/f"{study}-{fold}-{seed}-{arm}.npz"
                        if not destination.exists():
                            fit_fold(data,out,study,fold,seed,arm,device)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--only",choices=("all","static","trajectory"),default="all")
    a=p.parse_args()
    main(a.data,a.out,a.device,a.only)
