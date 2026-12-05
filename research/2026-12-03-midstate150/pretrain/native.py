"""Fresh matched native pretraining on paired cells, followed by real population transitions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("LCW_CORE", ROOT / "working"))))
from src.world.config import WorldConfig
from src.world.model import LatentWorld, decoded_rna_mean
from src.world.objectives import representation_loss


def dump(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def load_data(path):
    sources = [path / "state/base.npz", *sorted((path / "state").glob("extra-*.npz"))]
    pieces = {k: [] for k in ("x", "a", "am", "day", "sample", "split")}
    for item in sources:
        with np.load(item) as panel:
            for k in pieces:
                pieces[k].append(panel[k].astype(np.float32) if k in ("x","a") else panel[k])
    d = {k: np.concatenate(v) for k, v in pieces.items()}
    tr = d["split"] == 0
    fields = {}
    for k in ("x", "a"):
        x = d[k]
        if k == "a":
            x = np.where(d["am"], x, np.nan)
        mu = np.nan_to_num(np.nanmean(x[tr], axis=0))
        sd = np.nan_to_num(np.nanstd(x[tr], axis=0)).clip(.15)
        fields[k] = torch.from_numpy(np.nan_to_num((x-mu)/sd).clip(-8,8)).cuda()
        fields[k + "_mu"], fields[k + "_sd"] = torch.from_numpy(mu), torch.from_numpy(sd)
    fields.update(am=torch.from_numpy(d["am"]).cuda(), day=torch.from_numpy(d["day"]).cuda(),
                  sample=d["sample"], split=d["split"], day_cpu=d["day"])
    with np.load(path / "schema.npz") as schema:
        fields["genes"], fields["symbols"] = schema["gene"].tolist(), schema["symbol"].tolist()
    fields["files"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    return fields


def model_pair(genes):
    cfg = WorldConfig.small(genes, width=64, groups=16, latent=40, paired_dim=genes,
                            paired_prediction_weight=.25, action_dim=32)
    return LatentWorld(cfg).cuda(), nn.Linear(cfg.latent, 1).cuda()


def source(d, ids, obs, paired):
    x = d["x"][ids,None]
    s = dict(x=x, observed=obs[:,None], valid=torch.ones_like(x[...,0],dtype=torch.bool))
    if paired:
        s.update(paired=d["a"][ids,None], paired_mask=d["am"][ids,None])
    return s


@torch.no_grad()
def evaluate(m, clock, d, groups):
    m.eval()
    out = {}
    for name, ids in groups.items():
        ids = ids[np.linspace(0,len(ids)-1,min(len(ids),512),dtype=int)]
        g = torch.Generator(device="cuda").manual_seed(719)
        squares, counts, times = 0., 0, []
        for chunk in np.array_split(ids, max(1,(len(ids)+127)//128)):
            x = d["x"][chunk,None]
            obs = torch.rand(x.shape, generator=g, device="cuda") > .35
            z = m.encoder(x,obs)[0]
            squares += float(((m.decoder(z)-x)[~obs].square()).sum())
            counts += int((~obs).sum())
            if int(d["day_cpu"][chunk[0]]) != -1:
                times.extend((clock(z).sigmoid()[:,0,0]-(d["day"][chunk]-2)/5).abs().cpu().tolist())
        out[str(name)] = dict(mask_mse=squares/counts, phase_mae=float(np.mean(times)) if times else None)
    m.train()
    return out


def learn(args, d, out, arms=None):
    if arms is None:
        arms = {"rna": (False, False), "paired": (True, True)}
    groups = {str(s):np.flatnonzero((d["sample"]==s)&(d["split"]==0)) for s in np.unique(d["sample"][d["split"]==0])}
    hs = np.concatenate([g for g in groups.values() if d["day_cpu"][g[0]]>=0])
    heart = [g for g in groups.values() if d["day_cpu"][g[0]]<0]
    dev = {str(s):np.flatnonzero((d["sample"]==s)&(d["split"]==1)) for s in np.unique(d["sample"][d["split"]==1])}
    models, opts = {}, {}
    for key,(use_atac,use_phase) in arms.items():
        torch.manual_seed(615)
        m,c = model_pair(len(d["genes"]))
        if not use_atac:
            m.config = WorldConfig(**{**m.config.to_dict(),"paired_prediction_weight":0.})
        if args.resume_representation:
            saved=torch.load(args.resume_representation/(key+".pt"),map_location="cpu",weights_only=True)
            m.load_state_dict(saved["weights"]);c.load_state_dict(saved["clock"])
        models[key]=(m,c)
        opts[key]=torch.optim.AdamW([*m.parameters(),*c.parameters()],lr=args.learning_rate,weight_decay=.01)
    def save(key,file):
        m,c=models[key]
        torch.save(dict(config=m.config.to_dict(),weights=m.state_dict(),clock=c.state_dict(),
                        genes=d["genes"],symbols=d["symbols"],mu=d["x_mu"],sd=d["x_sd"]),out/file)
    if args.resume_representation:
        import shutil
        shutil.copyfile(args.resume_representation/"initial.pt",out/"initial.pt")
    else:
        save("paired" if "paired" in models else next(iter(models)), "initial.pt")
    rng = np.random.default_rng(args.order_seed)
    best = {k:float("inf") for k in models}
    age = dict.fromkeys(models,0)
    log=[]
    spent = dict.fromkeys(models,0.)
    start=time.perf_counter()
    step=0
    for step in range(1,args.max_steps+1):
        n=args.batch
        per=rng.multinomial(n-n//5,np.full(len(heart),1/len(heart)))
        ids=np.concatenate([rng.choice(g,k) for g,k in zip(heart,per)]+[rng.choice(hs,n//5)])
        torch.manual_seed(42100+step+args.order_seed-371)
        coverage=(.16 if step%4==0 else .90)
        obs=torch.rand((n,len(d["genes"])),device="cuda")<coverage
        for key,(m,c) in models.items():
            torch.cuda.synchronize()
            tick=time.perf_counter()
            torch.manual_seed(28000+step+args.order_seed-371)
            use_atac,use_phase=arms[key]
            s=source(d,ids,obs,use_atac)
            loss,_=representation_loss(m,s,paired_weight=.05,structure_weight=0,spatial_weight=0,relation_weight=0)
            if use_phase:
                ix=d["day"][ids]>=0
                z=m.encode({k:v[ix] for k,v in s.items() if k in ("x","observed","valid")})
                loss=loss+.12*(c(z).sigmoid().flatten()-(d["day"][ids][ix]-2)/5).square().mean()
            opt=opts[key]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(m.parameters())+list(c.parameters()),2.)
            opt.step()
            m.ema()
            torch.cuda.synchronize()
            spent[key]+=time.perf_counter()-tick
        if step%args.eval_every==0 or step==args.max_steps:
            row={"step":step,"wall_seconds":time.perf_counter()-start,"training_wall":spent.copy()}
            for key,(m,c) in models.items():
                scores=evaluate(m,c,d,dev)
                val=np.mean([item["mask_mse"] for item in scores.values()])
                if val < best[key]-.0002:
                    best[key],age[key]=val,0
                    save(key,key+".pt")
                else:
                    age[key]+=1
                row[key]=scores
            log.append(row)
            dump(out/"pretrain.json",dict(seed=615,order_seed=args.order_seed,learning_rate=args.learning_rate,
                 resume_from=str(args.resume_representation) if args.resume_representation else None,
                 gpu=torch.cuda.get_device_name(),training_groups={k:len(g) for k,g in groups.items()},
                 trace=log, hashes=d["files"],training_presentations=step*n,unique_training_cells=sum(map(len,groups.values()))))
            print("pretrain",step,row["wall_seconds"],best,flush=True)
            if row["wall_seconds"]>=args.seconds or (step>=args.minimum and min(age.values())>=args.patience):
                break
    for key in models:
        save(key,key+"-last.pt")
    return step


def restore(path):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    # The RNA comparator was fitted with the identical starting network, with the ATAC loss disabled.
    cfg=WorldConfig(**{**ck["config"],"paired_prediction_weight":.25})
    m=LatentWorld(cfg).cuda()
    c=nn.Linear(cfg.latent,1).cuda()
    m.load_state_dict(ck["weights"])
    c.load_state_dict(ck["clock"])
    return m,c,ck


def natural(out,d,arms=("paired","rna","initial")):
    results={}
    days=(2,3,7)
    for key in arms:
        m,clock,ck=restore(out/(key+".pt"))
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        for p in m.transition.parameters():
            p.requires_grad_(True)
        samples={}
        with torch.no_grad():
            for donor in ("13176","27678","31800","32606"):
                for day in days:
                    ix=np.flatnonzero((d["sample"]==donor)&(d["day_cpu"]==day))
                    x=d["x"][ix,None]
                    z=torch.cat([m.encoder(b,torch.ones_like(b,dtype=torch.bool))[0][:,0] for b in x.split(256)])
                    samples[donor,day]=(z,d["x"][ix].mean(0))
        cal=torch.cat([samples[donor,day][0] for donor in ("13176","27678") for day in days])
        m.latent_mean.copy_(cal.mean(0))
        m.latent_std.copy_(cal.std(0).clamp_min(.1))
        m.calibrated.fill_(True)
        def path(donor,indices):
            z=samples[donor,2][0][indices].unsqueeze(0)
            st=dict(z=m.normalize(z),valid=torch.ones(z.shape[:2],device=z.device,dtype=torch.bool),
                    context=z.new_zeros(1,m.config.width),source_time_hours=z.new_tensor([48.]))
            act=z.new_zeros((1,1,m.config.action_dim))
            pred=[]
            for begin,end in zip(days,days[1:]):
                st=m.step(st,act,act,event=torch.zeros(1,device=z.device,dtype=torch.long),
                          elapsed_hours=z.new_tensor([24.*(end-begin)]))
                pred.append(decoded_rna_mean(m,st)[0])
            return torch.stack(pred)
        def labels(donor):
            return torch.stack([samples[donor,day][1] for day in days[1:]])
        torch.manual_seed(407)
        opt=torch.optim.AdamW(m.transition.parameters(),lr=.001)
        trace=[];best=float("inf")
        for step in range(181):
            if step%20==0:
                with torch.no_grad():
                    score=float((path("31800",slice(None))-labels("31800")).square().mean())
                trace.append((step,score))
                if score<best:
                    best=score
                    ck.update(weights=m.state_dict())
                    torch.save(ck,out/(key+"-natural.pt"))
            if step==180:break
            donor=("13176","27678")[step%2]
            ids=torch.randint(len(samples[donor,2][0]),(64,),device="cuda")
            yhat=path(donor,ids)
            loss=(yhat-labels(donor)).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(m.transition.parameters(),2.);opt.step()
        m.load_state_dict(torch.load(out/(key+"-natural.pt"),weights_only=True)["weights"])
        with torch.no_grad():
            pred=path("32606",slice(None))
            truth=labels("32606")
            average=(labels("13176")+labels("27678"))/2
            np.savez(out/(key+"-natural-test.npz"),prediction=pred.cpu().numpy(),truth=truth.cpu().numpy(),reference=average.cpu().numpy())
            results[key]=dict(development=trace,rmse=(pred-truth).square().mean(1).sqrt().tolist(),
                              reference=(average-truth).square().mean(1).sqrt().tolist())
    dump(out/"natural.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("/root/autodl-tmp/lcw_multistream_20261203/fusion"))
    p.add_argument("--out",type=Path,default=ROOT/"run")
    p.add_argument("--batch",type=int,default=192)
    p.add_argument("--max-steps",type=int,default=100000)
    p.add_argument("--eval-every",type=int,default=300)
    p.add_argument("--minimum",type=int,default=6000)
    p.add_argument("--patience",type=int,default=10)
    p.add_argument("--seconds",type=int,default=7050)
    p.add_argument("--learning-rate",type=float,default=.0007)
    p.add_argument("--order-seed",type=int,default=371)
    p.add_argument("--resume-representation",type=Path)
    p.add_argument("--mode",choices=["pretrain","natural","all"],default="all")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    data=load_data(args.data)
    if args.mode!="natural":
        learn(args,data,args.out)
    if args.mode!="pretrain":
        natural(args.out,data)
