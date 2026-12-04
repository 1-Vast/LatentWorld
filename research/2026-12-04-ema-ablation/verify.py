"""Rebuild observed targets, replay open-loop predictions, and aggregate by culture."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from prepare import STUDIES
from train import ARMS, FOLDS, SEEDS, pretrain
from src.world.data import Archive, GeneStats
from src.world.model import decoded_rna_mean
from src.world.training import TrainConfig, file_hash, load_world, read
from src.world.trajectory import fit_transition, load_stepper


def verify_source(root, folder, panel, days, tag):
    sample_axis=np.load(root/folder/"genes.npy")
    col=[np.flatnonzero(sample_axis==name).item() for name in panel["genes"]]
    group,donor,stage=(np.load(root/folder/f"{key}.npy") for key in ("group","donor","stage"))
    raw=np.load(root/folder/"x.npy",mmap_mode="r")
    scale=np.float32(np.log(2)) if tag=="cuomo" else np.float32(1)
    observed=np.empty_like(panel["full"])
    for j,(g,d) in enumerate(zip(panel["culture"],panel["donor"])):
        for h,day in enumerate(days):
            i=np.flatnonzero((group==g)&(donor==d)&(stage==day))
            assert len(i)==panel["counts"][j,h]
            v=raw[np.ix_(i,col)]*scale
            observed[j,h]=np.sum(v,axis=0,dtype=np.float64)/len(v)
            selected=panel["sampled"][j,h,panel["keep"][j,h]]
            assert np.isin(selected,i).all() and len(set(selected))==len(selected)
            np.testing.assert_allclose(raw[np.ix_(selected,col)]*scale,panel["draw"][j,h,:len(selected)],atol=1e-7,rtol=0)
    np.testing.assert_allclose(observed,panel["full"],atol=1e-7,rtol=0)
    return observed


@torch.inference_mode()
def forecast(checkpoint, panel, index, device):
    model,_,stats=load_stepper(checkpoint,device)
    world=model.world
    x=torch.as_tensor(panel["draw"][index,0],device=device)
    valid=torch.as_tensor(panel["keep"][index,0],device=device)
    m=valid[...,None].expand_as(x)
    hours=torch.full((len(index),),float(panel["hours"][0]),device=device)
    state=world.initial_state(dict(x=stats.transform(x,m),valid=valid,observed=m,source_time_hours=hours))
    zero=x.new_zeros((len(index),1,world.config.action_dim))
    t=[torch.full_like(hours,float(v)) for v in np.diff(panel["hours"])]
    natural=[torch.zeros_like(hours,dtype=torch.long)]*2
    path=world.rollout(state,[zero,zero],[zero,zero],elapsed_hours=t,events=natural)
    return torch.stack([stats.inverse(decoded_rna_mean(world,s)) for s in path],dim=1).cpu().numpy()


def independent_ridge(panel,tr,te,alpha):
    raw=panel["draw"].astype(np.float64)
    avg=np.stack([[v[m].mean(0) for v,m in zip(row,mask)] for row,mask in zip(raw,panel["keep"])])
    source=avg[:,0]
    center=source[tr].mean(0)
    sd=source[tr].std(0)
    standardized=(source-center)/np.where(sd>1e-5,sd,1.)
    U,s,V=np.linalg.svd(standardized[tr],full_matrices=False)
    targets=avg[tr,1:]
    ymean=targets.mean(0)
    out=[]
    for h,a in enumerate(alpha):
        weights=V.T@((s/(s*s+source.shape[-1]*a))[:,None]*(U.T@(targets[:,h]-ymean[h])))
        out.append(standardized[te]@weights+ymean[h])
    return np.stack(out,axis=1)


def contrast(left,right):
    delta=left-right
    rng=np.random.default_rng(116)
    repeats=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
    return dict(delta=delta.mean(0).tolist(), groups_better=(delta<0).sum(0).tolist(),
                descriptive_ci=np.quantile(repeats,[.025,.975],axis=0).T.tolist())


def replay(data,root,weights,device):
    result={}
    for tag,(folder,days,_) in STUDIES.items():
        panel=dict(np.load(data/f"{tag}.npz",allow_pickle=False))
        measured=verify_source(root,folder,panel,days,tag)
        records=defaultdict(dict)
        times=sorted(set(panel["culture"]))
        forecast_max, ridge_max, chosen_epochs, shared_donors = 0.,0.,defaultdict(list),0
        for d in set(panel["donor"]):
            shared_donors += len(set(panel["culture"][panel["donor"]==d]))>1
        for fold in FOLDS:
            tr,va,te=(panel[f"{s}_{fold}"] for s in ("train","val","test"))
            for entities in (panel["donor"],panel["culture"]):
                parts=[set(entities[k]) for k in (tr,va,te)]
                assert len(set.union(*parts))==sum(map(len,parts))
            for g in set(panel["culture"][te]):
                assert set(np.flatnonzero(panel["culture"]==g))<=set(te)
            for seed in SEEDS:
                for arm in ARMS:
                    pt=weights/f"{tag}-{fold}-{seed}-{arm}.pt"
                    a=np.load(pt.with_suffix(".npz"),allow_pickle=False)
                    meta=json.loads(pt.with_suffix(".json").read_text())
                    assert file_hash(pt)==meta["checkpoint_hash"]
                    assert file_hash(weights/f"static-{seed}-{arm}.pt")==meta["parent_hash"]
                    archive=read(pt)
                    chosen_epochs[arm].append(min(archive["history"],key=lambda h:h["validation"])["step"])
                    np.testing.assert_array_equal(te,a["test_indices"])
                    scored=measured[te,1:]
                    np.testing.assert_allclose(a["observed"],scored,rtol=0,atol=1e-7)
                    replayed=forecast(pt,panel,te,device)
                    forecast_max=max(forecast_max,float(np.abs(a["open"]-replayed).max()))
                    direct=independent_ridge(panel,tr,te,meta["direct_alpha"])
                    ridge_max=max(ridge_max,float(np.abs(a["rna_direct"]-direct).max()))
                    for m,v in ((arm,a["open"]),("direct_"+arm,a["latent_direct"]),("rna_direct",direct),
                                ("common",a["common"]),("persistence",a["persistence"]),
                                ("displacement_"+arm,a["open"]-a["origin"][:,None]+measured[te,:1]),
                                ("restart_"+arm,a["restart"][:,None]),("origin_"+arm,a["origin"][:,None])):
                        target=measured[te,:1] if m.startswith("origin") else (scored[:,1:] if m.startswith("restart") else scored)
                        error=np.linalg.norm(v-target,axis=-1)/np.sqrt(scored.shape[-1])
                        for g in set(panel["culture"][te]):
                            val=error[panel["culture"][te]==g].mean(axis=0)
                            if (g,seed) in records[m]:
                                np.testing.assert_array_equal(val,records[m][g,seed])
                            records[m][g,seed]=val
        assert forecast_max<1e-5 and ridge_max<1e-8
        grids={m:np.asarray([[r[g,s] for s in SEEDS] for g in times]) for m,r in records.items()}
        averaged={m:v.mean(1) for m,v in grids.items()}
        result[tag]=dict(histories=len(panel["draw"]),donors=len(set(panel["donor"])),cultures=len(times),
                         donors_with_multiple_cultures=shared_donors,
                         scores={m:v.mean(0).tolist() for m,v in averaged.items()},
                         seeded={m:v.mean(0).tolist() for m,v in grids.items()},
                         teacher_minus_none=contrast(averaged["ema"],averaged["reconstruct"]),
                         teacher_minus_rna_direct=contrast(averaged["ema"],averaged["rna_direct"]),
                         group_detail={g:{m:v[i].tolist() for m,v in averaged.items()} for i,g in enumerate(times)},
                         replay_model_count=len(FOLDS)*len(SEEDS)*len(ARMS),max_model_difference=forecast_max,
                         max_direct_difference=ridge_max,validation_best_steps=dict(chosen_epochs))
    return result


def poison(data, weights, out, device):
    result={}
    for study in STUDIES:
        archive=dict(np.load(data/f"{study}-0.npz",allow_pickle=False))
        held=archive["split"]=="test"
        archive["target_x"][held]+=11.
        archive["source_x"][held & (archive["step_index"]==1)]+=11.
        path=out/f"{study}-poison.npz"
        np.savez_compressed(path,**archive)
        cp=out/f"{study}-poison.pt"
        cfg=TrainConfig(steps=160,batch=12,cap=24,seed=71,device=device,eval_every=40,lr=.001,spatial_mode="off")
        fit_transition(path,weights/"static-71-ema.pt",cp,cfg,horizon=2,path_batching="group")
        model=read(cp)
        orig=read(weights/f"{study}-0-71-ema.pt")
        assert model["history"]==orig["history"]
        assert all(torch.equal(t,orig["world_state"][k]) for k,t in model["world_state"].items())
        result[study]=len(model["world_state"])
    return result


def static_trace(data,weights,out,device):
    digests={}
    for arm in ARMS:
        trace=hashlib.sha256()
        local=out/f"static-71-{arm}-traced.pt"
        pretrain(data/"static.npz",local,71,arm,device,trace)
        archived=read(weights/f"static-71-{arm}.pt")
        repeated=read(local)
        assert repeated["history"]==archived["history"]
        assert all(torch.equal(t,archived["world_state"][k]) for k,t in repeated["world_state"].items())
        digests[arm]=trace.hexdigest()
    assert not all(torch.equal(t,read(weights/"static-71-ema.pt")["world_state"][k])
                   for k,t in read(weights/"static-71-reconstruct.pt")["world_state"].items() if k.startswith("encoder."))
    assert len(set(digests.values()))==1
    return digests


@torch.inference_mode()
def masked_rna(data, weights, device):
    """Apply the same unseen masks and score the same directly measured genes."""
    atlas=Archive(data/"static.npz","static")
    idx=atlas.indices("test")
    result={}
    for seed in SEEDS:
        for arm in ARMS:
            payload=read(weights/f"static-{seed}-{arm}.pt",device)
            model=load_world(payload,device).eval()
            stats=GeneStats(**payload["stats"])
            rng=torch.Generator(device=device).manual_seed(67)
            rows=defaultdict(list)
            for ix in np.array_split(idx,12):
                src=atlas.batch(ix,stats,device,24)["source"]
                x,seen,valid=(src[k] for k in ("x","observed","valid"))
                throw=torch.rand((*valid.shape,model.config.groups),generator=rng,device=device)<.35
                throw[...,0]&=~throw.all(-1)
                z,_=model.encoder(x,seen,throw)
                hidden=throw[...,model.encoder.gene_groups]&seen&valid[...,None]
                raw_error=stats.inverse(model.decoder(z))-stats.inverse(x)
                err=(raw_error.square()*hidden).sum((1,2)).cpu().numpy()
                count=hidden.sum((1,2)).cpu().numpy()
                for group,s,n in zip(atlas.groups[ix],err,count):
                    rows[str(group)].append((float(s),int(n)))
            result[f"{seed}-{arm}"]={g:float(np.sqrt(sum(k for k,_ in v)/sum(n for _,n in v))) for g,v in rows.items()}
    return result


def equal_stage1b_initialization(weights):
    result={}
    for seed in SEEDS:
        left,right=(read(weights/f"static-{seed}-{arm}.pt") for arm in ARMS)
        for field in ("stats","schema","train_config","world_config","archive_hash"):
            assert left[field]==right[field], field
        keys=[k for k in left["world_state"] if k.startswith("transition.")]
        assert all(torch.equal(left["world_state"][k],right["world_state"][k]) for k in keys)
        result[str(seed)]=len(keys)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for filename in ("data","root","weights","output"):
        parser.add_argument(filename,type=Path)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--audit-training",action="store_true")
    args=parser.parse_args()
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(exist_ok=True,parents=True)
    if args.audit_training:
        control=dict(static_trace=static_trace(args.data,args.weights,args.output,args.device),
                     poison_weight_tensors=poison(args.data,args.weights,args.output,args.device))
        (args.output/"training-audit.json").write_text(json.dumps(control,indent=2)+"\n")
    else:
        initial=equal_stage1b_initialization(args.weights)
        result=replay(args.data,args.root,args.weights,args.device)
        (args.output/"results.json").write_text(json.dumps(result,indent=2)+"\n")
        mask=masked_rna(args.data,args.weights,args.device)
        (args.output/"mask-replay.json").write_text(json.dumps(mask,indent=2)+"\n")
        (args.output/"initialization.json").write_text(json.dumps(initial,indent=2)+"\n")
        print(json.dumps({s:r["scores"] for s,r in result.items()}),flush=True)
