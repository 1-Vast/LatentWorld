"""Matched native two-step vs direct training from identical measured origins."""
import hashlib
import json
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict
from src.world import training
from src.world.model import decoded_rna_mean
from src.world.data import Archive, GeneStats
from src.world.path_batch import advance, _labels
from src.drug.model import ConditionedExperiment
from native_pretrain import ROOT, SEED


def take(d, ix):
    return {k:v[ix] for k,v in d.items()}


def cache(model, archive, stats):
    states, labels, cond, schedule = [], [], [], []
    for s in range(0,archive.n,16):
        ix=np.arange(s,min(s+16,archive.n))
        b=archive.batch(ix,stats,"cuda",64)
        states.append(model.world.initial_state(b["source"]))
        labels.append(_labels(model.world,b["target"]))
        cond.append({k:b["condition"][k] for k in ("active","intensity")})
        schedule.append({k:b["source"][k] for k in ("elapsed_hours","event")})
    return tuple({k:torch.cat([v[k] for v in batches]) for k in batches[0]} for batches in (states,labels,cond,schedule))


def step(model,state,cond,schedule,ix,extra=None):
    s=take(schedule,ix)
    if extra is not None:
        s["elapsed_hours"]=s["elapsed_hours"]+schedule["elapsed_hours"][extra]
    return advance(model,state,{"condition":take(cond,ix),"source":s},"pretreatment")


def obj(model,state,y):
    err=(decoded_rna_mean(model.world,state)-y["target_y"]).masked_fill(~y["observed"],0)
    return err.square().sum(1)/y["observed"].sum(1)+(model.world.state_mean(state)-y["target_z"]).square().mean(1)


def fit(parent, mode, data, d, windows):
    net=ConditionedExperiment(training.load_world(parent,"cuda"),None,"pretreatment").eval().requires_grad_(False)
    for name,p in net.world.transition.named_parameters():
        p.requires_grad_(name.startswith("drift_") or name=="protocol_weights")
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=3e-4)
    state,labels,cond,schedule=data
    rng=np.random.default_rng(SEED)
    def predict(rows):
        x,y=rows.T
        s=take(state,x)
        mid=step(net,s,cond,schedule,x)
        end=step(net,mid,cond,schedule,y) if mode=="open" else step(net,s,cond,schedule,x,y)
        return s,mid,end
    def loss(rows):
        _,mid,end=predict(rows)
        return (obj(net,mid,take(labels,rows[:,0]))+obj(net,end,take(labels,rows[:,1])))/2
    role=d.splits[windows[:,0]];group=d.groups[windows[:,0]]
    tr,va,te=[np.flatnonzero(role==s) for s in ("train","val","test")]
    best=np.inf; hist=[]; train_params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    for i in range(1,161):
        pick=rng.choice(tr,24,replace=False)
        opt.zero_grad(set_to_none=True)
        v=loss(windows[pick]).mean()
        v.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i%40==0:
            with torch.no_grad():
                values=torch.cat([loss(windows[ix]) for ix in np.array_split(va,1+len(va)//24)]).cpu().numpy()
                val=np.mean([values[group[va]==g].mean() for g in np.unique(group[va])])
                hist.append([i,float(v),float(val)])
                if val<best:
                    best=val; checkpoint=training._cpu_state(net.world.transition)
    net.world.transition.load_state_dict(checkpoint)
    name=parent.get("control","pretrained").split()[0]+"-"+mode
    torch.save(checkpoint,name+".pt")
    rows=windows[te]; x,y=rows.T
    with torch.no_grad():
        all_results=defaultdict(list)
        # Estimate the first displacement in latent space by group, using training folds only.
        ref=defaultdict(lambda:defaultdict(list))
        for chunk in np.array_split(tr,1+len(tr)//24):
            a=windows[chunk,0]
            state0=take(state,a)
            mid=step(net,state0,cond,schedule,a)
            delta=net.world.state_mean(mid)-net.world.state_mean(state0)
            for row,value in zip(a,delta):
                ref[(d.data["background_id"][row],d.data["source_time_hours"][row])][d.groups[row]].append(value)
        common={k:torch.stack([torch.stack(vals).mean(0) for vals in gg.values()]).mean(0) for k,gg in ref.items()}
        for ix in np.array_split(np.arange(len(te)),1+len(te)//24):
            a,b=x[ix],y[ix]
            origin,mid,end=predict(rows[ix])
            vals={"prediction":decoded_rna_mean(net.world,end), "origin":decoded_rna_mean(net.world,origin),
                  "mid":decoded_rna_mean(net.world,mid)}
            if mode=="open":
                dis=torch.stack([common[d.data["background_id"][r],d.data["source_time_hours"][r]] for r in a])
                s={**mid,"z":(origin["z"]+dis[:,None]).masked_fill(~origin["valid"][...,None],0)}
                vals["skip"]=decoded_rna_mean(net.world,step(net,s,cond,schedule,b))
                vals["restart"]=decoded_rna_mean(net.world,step(net,take(state,b),cond,schedule,b))
            for k,v in vals.items():
                all_results[k].append(v.cpu().numpy()*np.array(parent["stats"]["std"])+np.array(parent["stats"]["mean"]))
        output={k:np.concatenate(v) for k,v in all_results.items()}
        available=labels["observed"][y].cpu().numpy()
        truth=labels["target_y"][y].cpu().numpy()*np.array(parent["stats"]["std"])+np.array(parent["stats"]["mean"])
        results={}
        for panel in ("Cuomo","Jerber"):
            ids=np.flatnonzero(d.data["background_id"][x]==panel)
            groups=d.groups[x[ids]]
            scores={}
            for k,pred in output.items():
                if k in ("origin","mid"):continue
                l=(((pred[ids]-truth[ids])**2)*available[ids]).sum(1)/available[ids].sum(1)
                score={str(g):float(l[groups==g].mean()**.5) for g in np.unique(groups)}
                scores[k]=dict(rmse=float(np.mean(np.square(list(score.values())))**.5),culture_rmse=score)
            results[panel]=scores
    np.savez_compressed("native-"+name+".npz",**output,truth=truth,observed=available,groups=d.groups[x],panel=d.data["background_id"][x])
    return dict(results=results,history=hist,trainable=train_params,rows=len(rows),train_windows=len(tr),val_windows=len(va),
                frozen_encoder_exact=all(torch.equal(v.cpu(),parent["world_state"]["encoder."+k]) for k,v in net.world.encoder.state_dict().items()))


def main():
    archive=Archive(ROOT/"large/temporal/edges.npz","endpoint")
    windows=np.array([p[j:j+2] for p in archive.trajectories for j in range(len(p)-1)])
    assert np.all(archive.data["event"]==0)
    result={}
    for tag,filename in (("pretrained","tabula-parent.pt"),("random","random-parent.pt")):
        p=training.read(filename)
        training.audit_parent(p,archive)
        assert p["schema"]["feature_names"]==list(archive.features)
        model=ConditionedExperiment(training.load_world(p,"cuda"),None,"pretreatment").eval().requires_grad_(False)
        with torch.no_grad(): features=cache(model,archive,GeneStats(**p["stats"]))
        for arm in ("open","direct"):
            result[tag+" "+arm]=fit(p,arm,features,archive,windows)
            Path("native-temporal.json").write_text(json.dumps(result,indent=2))
            print(tag,arm,result[tag+" "+arm]["results"],flush=True)


if __name__=="__main__":
    main()
