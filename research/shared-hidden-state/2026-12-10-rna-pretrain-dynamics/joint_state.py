"""Does a shared flow's multi-step future loss improve an 8-D projection of a frozen RNA encoder?"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn

import rna_flow as base
from src.world.data import Archive, GeneStats
from src.world.training import read, load_world, file_hash


RANK, SEED, WARM, STEPS, RAMP, LR = 8, 406, 60, 120, 30, .002
ARMS = ("frozen", "detach", "joint")


def tensor(x, dev):
    return torch.as_tensor(x,dtype=torch.float32,device=dev)


def state_arrays(model):
    return {k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}


def fingerprint(d):
    h=hashlib.sha256()
    for k,v in sorted(d.items()):
        h.update(k.encode()); h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


@torch.inference_mode()
def static_states(args, features):
    payload=read(str(args.parent),"cpu")
    archive=Archive(str(args.static),"static")
    if payload["stage"]!="representation" or file_hash(args.static)!=payload["archive_hash"]:
        raise ValueError("Static archive must match the representation checkpoint")
    np.testing.assert_array_equal(archive.features,features)
    model=load_world(payload,args.device).eval().requires_grad_(False)
    stats=GeneStats(**payload["stats"])
    z=[]
    for start in range(0,archive.n,args.batch):
        ids=np.arange(start,min(start+args.batch,archive.n))
        src=archive.batch(ids,stats,args.device,cap=None)["source"]
        z.append(model.state_mean(model.initial_state(src)).cpu().numpy())
    donor=archive.data.get("source_donor_id",archive.data.get("donor_id",archive.groups))
    if np.asarray(donor).shape!=(archive.n,):
        raise ValueError("Static donor IDs must identify one donor per bag")
    return dict(z=np.vstack(z),group=archive.groups,donor=donor,source_id=archive.sources,
                split=archive.splits,row=np.arange(archive.n))


def geometry(bags):
    use=bags["split"]=="train"
    w=base.balance(bags["donor"][use],bags["source_id"][use])
    x=bags["z"][use].astype(float)
    mu=w@x
    sd=np.sqrt(w@((x-mu)**2)); sd[sd<1e-8]=1.
    x=(x-mu)/sd
    cov=x.T@(w[:,None]*x)
    eig,v=np.linalg.eigh(cov)
    if eig[-RANK]<1e-8:
        raise ValueError("Static bags do not support the fixed rank")
    return mu,sd,cov,v[:,::-1][:,:RANK].copy(),np.sqrt(eig[::-1][:RANK]).copy()


class World(nn.Module):
    def __init__(self, p, eigscale, cov, slopes, intercepts, device):
        super().__init__()
        self.projection=nn.Parameter(tensor(p,device))
        self.register_buffer("eigscale",tensor(eigscale,device))
        self.register_buffer("cov",tensor(cov,device))
        self.A=nn.Parameter(torch.zeros(RANK,RANK,device=device))
        self.offset=nn.Parameter(torch.zeros(len(intercepts),RANK,device=device))
        self.clock=nn.Parameter(torch.zeros(2,RANK,device=device))
        self.reader=nn.Parameter(tensor(slopes,device))
        self.intercept=nn.Parameter(tensor(intercepts,device))

    def basis(self):
        q,r=torch.linalg.qr(self.projection)
        return q*torch.where(torch.diag(r)<0,-1.,1.)

    def speed(self,z,t,study):
        c=torch.log1p(t)
        return z@self.A + self.offset[study] + torch.stack((c,c*c),dim=1)@self.clock

    def advance(self,z,t,h,study):
        # Midpoint RK2, four substeps over one measured physical interval.
        for k in range(4):
            now=t+h*(k/4)
            half=h[:,None]/8
            v=self.speed(z,now,study)
            z=z+2*half*self.speed(z+half*v,now+h/8,study)
        return z

    def decode(self,z,study):
        return z@self.reader+self.intercept[study]


def initialize_readout(x0,x1,y0,y1,p,scale,study,support,tr,group,trajectory,source_id,target_id):
    z=np.vstack((x0[tr],x1[tr]))@p/scale
    s=np.tile(study[tr],2); y=np.vstack((y0[tr],y1[tr]))
    w=base.balance(s,np.tile(group[tr],2),np.tile(trajectory[tr],2),np.r_[source_id[tr],target_id[tr]])
    x=np.column_stack((z,*(s==a for a in range(1,len(support)))))
    slopes=np.zeros((RANK,y.shape[1])); intercepts=np.zeros((len(support),y.shape[1]))
    # A single slope per gene. Different measured panels require different
    # eligible rows; the intercept is the only study-specific reader parameter.
    for pattern in np.unique(support.T,axis=0):
        if not pattern.any():
            continue
        genes=np.flatnonzero((support.T==pattern).all(axis=1)); ids=np.flatnonzero(pattern[s])
        fit=base.ridge(x[ids],y[np.ix_(ids,genes)],w[ids],base.PENALTY)
        coef=fit["coef"]/fit["scale"][:,None]
        offset=fit["bias"]-fit["mean"]@coef
        slopes[:,genes]=coef[:RANK]
        intercepts[:,genes]=offset
        intercepts[1:,genes]+=coef[RANK:]
    return slopes,intercepts


def prepare(d,mu,sd,device):
    tr=d["split"]=="train"; studies,study=np.unique(d["background_id"],return_inverse=True)
    g=d["group_id"]; trajectories=d["trajectory_id"]
    pair=[]
    for tid in np.unique(trajectories):
        rows=np.flatnonzero(trajectories==tid); rows=rows[np.argsort(d["step_index"][rows])]
        pair.extend(zip(rows[:-1],rows[1:]))
    i,j=np.asarray(pair,int).T
    np.testing.assert_array_equal(d["target_id"][i],d["source_id"][j])
    np.testing.assert_array_equal(d["split"][i],d["split"][j])
    np.testing.assert_allclose(d["source_time_hours"][i]+d["elapsed_hours"][i],d["source_time_hours"][j])
    x0=(d["source_z"]-mu)/sd; x1=(d["target_z"]-mu)/sd
    unit=np.array([np.median(d["elapsed_hours"][tr&(study==a)]) for a in range(len(studies))])
    support=np.vstack([(d["target_mask"][tr&(study==a)] & d["source_mask"][tr&(study==a)]).all(axis=0)
                       for a in range(len(studies))])
    for key in ("target_rna","source_rna"):
        if not np.isfinite(d[key][support[study]]).all():
            raise ValueError("Held-out bag missing a training-defined measured gene")
    et=np.flatnonzero(tr); it=i[tr[i]]; jt=j[tr[i]]
    assert tr[it].all() and tr[jt].all()
    known=dict(x0=tensor(x0,device),x1=tensor(x1,device),t=tensor(d["source_time_hours"]/unit[study],device),
               h=tensor(d["elapsed_hours"]/unit[study],device),
               s=torch.as_tensor(study,device=device),m=tensor(support[study],device),
               y=tensor(np.where(support[study],d["target_rna"],0.),device))
    index={k:torch.as_tensor(v,device=device) for k,v in (("et",et),("it",it),("jt",jt))}
    index["we"]=tensor(base.balance(study[et],g[et],trajectories[et]),device)
    index["wh"]=tensor(base.balance(study[it],g[it],trajectories[it]),device)
    return known,index,dict(x0=x0,x1=x1,i=i,j=j,study=study,studies=studies,support=support,unit=unit)


def objectives(model,data,index,arm,ramp):
    e,i,j=(index[k] for k in ("et","it","jt"))
    s,t,h=(data[k] for k in ("s","t","h"))
    true_basis=model.basis()
    p=true_basis.detach() if arm=="frozen" else true_basis
    # The forward value stays P. Only the temporal gradients entering P are ramped.
    temporal_p=p.detach()+ramp*(p-p.detach())
    a=(data["x0"][e]@temporal_p)/model.eigscale
    b=(data["x1"][e]@temporal_p)/model.eigscale
    a0=a.detach(); delta=(b-a).detach()
    fm=delta.new_zeros(())
    for u,w in zip(base.U,base.QUAD):
        v=model.speed(a0+float(u)*delta,t[e]+float(u)*h[e],s[e])
        fm=fm+float(w)*(index["we"]*((h[e,None]*v-delta)**2).mean(1)).sum()
    one=model.advance(a,t[e],h[e],s[e])
    src=(data["x0"][i]@temporal_p)/model.eigscale
    mid=model.advance(src,t[i],h[i],s[i])
    end=model.advance(mid.detach() if arm=="detach" else mid,t[j],h[j],s[j])
    def loss(z,rows,weights):
        err=(model.decode(z,s[rows])-data["y"][rows])**2
        mask=data["m"][rows]
        return (weights*((err*mask).sum(1)/mask.sum(1))).sum()
    stat=(torch.trace(model.cov)-torch.trace(p.T@model.cov@p))/len(model.cov)
    return torch.stack((stat,fm,loss(one,e,index["we"]),loss(end,j,index["wh"]))),mid


def optimize(model,data,index,arm,n,denom,warm=False):
    optimizer=torch.optim.Adam(model.parameters(),lr=LR)
    trace=[]
    for k in range(n):
        r=0. if warm or arm=="frozen" else min(1.,(k+1)/RAMP)
        vals,_=objectives(model,data,index,arm,r)
        total=(vals/denom).sum()
        if not torch.isfinite(total):
            raise ValueError("Nonfinite full-batch loss")
        optimizer.zero_grad(set_to_none=True); total.backward(); optimizer.step()
        trace.append([float(r),*vals.detach().cpu().tolist()])
    return np.asarray(trace)


@torch.no_grad()
def rollout(model,data,extra,d):
    x,t,h,s=(data[k] for k in ("x0","t","h","s"))
    i0,j0=extra["i"],extra["j"]
    i=torch.as_tensor(i0,device=x.device); j=torch.as_tensor(j0,device=x.device)
    z=x@model.basis()/model.eigscale
    mid=model.advance(z[i],t[i],h[i],s[i])
    current={k:model.advance(v,t[j],h[j],s[j]) for k,v in (("open",mid),("skip",z[i]),("restart",z[j]))}
    donor=base.donor_map(i0,j0,d["group_id"],d["background_id"],d["source_time_hours"],d["elapsed_hours"],d["split"])
    ids=torch.as_tensor(donor,device=x.device)
    swap=z[i]+(mid[ids]-z[i[ids]])
    swap[ids<0]=float("nan")
    current["swap"]=model.advance(swap,t[j],h[j],s[j])
    observed=extra["support"][extra["study"][i0]]
    def read(v):
        pred=model.decode(v,s[i]).cpu().numpy().copy()
        pred[~observed]=np.nan
        return pred
    out=dict(source_z=z[i].cpu().numpy(),true_mid_z=z[j].cpu().numpy(),mid_z=mid.cpu().numpy(),mid_rna=read(mid))
    for key,v in current.items():
        out[key+"_z"]=v.cpu().numpy();out[key+"_rna"]=read(v)
    out["end_z"]=out["open_z"]
    return out,donor


def main(args):
    torch.manual_seed(SEED); torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    with np.load(args.edges,allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    info=json.loads((args.edges.parent/"summary.json").read_text(encoding="utf-8"))
    parent_sha=file_hash(args.parent)
    if info["parent_hash"]!=parent_sha:
        raise ValueError("Population features and static features require the identical Stage 1A checkpoint")
    args.out.mkdir(parents=True,exist_ok=True)
    bags=static_states(args,d["feature_names"])
    np.savez_compressed(args.out/"static.npz",**bags)
    mu,sd,cov,p,scale=geometry(bags)
    data,index,extra=prepare(d,mu,sd,args.device)
    i,j=extra["i"],extra["j"]
    study,support=extra["study"],extra["support"]
    slopes,offset=initialize_readout(extra["x0"],extra["x1"],d["source_rna"],d["target_rna"],p,scale,
                                    study,support,d["split"]=="train",d["group_id"],d["trajectory_id"],
                                    d["source_id"],d["target_id"])
    common=World(p,scale,cov,slopes,offset,args.device)
    initial=state_arrays(common)
    denom=objectives(common,data,index,"frozen",0.)[0].detach().clamp_min(1e-6)
    warm_trace=optimize(common,data,index,"frozen",WARM,denom,warm=True)
    fork=state_arrays(common)
    weights=dict(static_mean=mu,static_scale=sd,static_cov=cov,static_pca=p,pc_sd=scale,
                 time_unit=extra["unit"],studies=extra["studies"],support=support,loss_scale=denom.cpu().numpy(),
                 static_train_rows=np.flatnonzero(bags["split"]=="train"),warm_trace=warm_trace,
                 **{k:v.cpu().numpy() for k,v in index.items()})
    base.store(weights,"initial",initial);base.store(weights,"fork",fork)
    pred=dict(first=i,last=j,group_id=d["group_id"][i],trajectory_id=d["trajectory_id"][i],split=d["split"][i],
              background_id=d["background_id"][i],start_hours=d["source_time_hours"][i],first_hours=d["elapsed_hours"][i],
              second_hours=d["elapsed_hours"][j],source_id=d["source_id"][i],mid_id=d["source_id"][j],
              end_id=d["target_id"][j],feature_names=d["feature_names"])
    for key in ("source_canonical_donor_id","source_donor_id"):
        if key in d:
            pred[key]=d[key][i]
    masks=support[study[i]]
    for key,v in (("source_rna",d["source_rna"][i]),("mid_rna",d["source_rna"][j]),("end_rna",d["target_rna"][j])):
        pred[key]=np.where(masks,v,np.nan)
    for key in ("direct_rna","common_rna"):
        pred[key]=np.full_like(pred["source_rna"],np.nan)
    for a in range(len(support)):
        rows=np.flatnonzero(study[i]==a);axes=np.flatnonzero(support[a]); mask=np.ix_(rows,axes)
        x,y=pred["source_rna"][mask],pred["end_rna"][mask]
        sch=np.column_stack((pred["start_hours"][rows],pred["first_hours"][rows],pred["second_hours"][rows]))
        sp=pred["split"][rows]
        result,_,ref,params=base.direct(x,y,sch,sp=="train",sp=="val",pred["group_id"][rows],pred["trajectory_id"][rows])
        pred["direct_rna"][mask]=result;pred["common_rna"][mask]=ref
        base.store(weights,f"direct_s{a}",params)
    reports,probe={},{}
    for arm in ARMS:
        m=copy.deepcopy(common)
        assert fingerprint(state_arrays(m))==fingerprint(fork)
        losses,mid=objectives(m,data,index,arm,1.)
        gp,gm=torch.autograd.grad(losses[3],(m.projection,mid),allow_unused=True)
        probe[arm]=dict(h2=float(losses[3].detach()),d_h2_d_projection=0. if gp is None else float(gp.norm()),
                        d_h2_d_mid=0. if gm is None else float(gm.norm()))
        weights[arm+"_trace"]=optimize(m,data,index,arm,STEPS,denom)
        base.store(weights,arm,state_arrays(m))
        vals,donor=rollout(m,data,extra,d)
        base.store(pred,arm,vals);pred["donor_window"]=donor
        learned=m.basis().detach().cpu().numpy().astype(float)
        weights[arm+"_effective_basis"]=learned
        static={}
        for role in ("train","val","test"):
            rows=np.flatnonzero(bags["split"]==role)
            w=base.balance(bags["donor"][rows],bags["source_id"][rows])
            x=(bags["z"][rows]-mu)/sd
            static[role]=float(w@np.mean((x-(x@learned)@learned.T)**2,axis=1))
        reports[arm]=dict(static_reconstruction_mse=static,
                          principal_angle_degrees=np.degrees(np.arccos(np.clip(np.linalg.svd(p.T@learned,compute_uv=False),0,1))).tolist())
    assert probe["joint"]["d_h2_d_projection"]>0 and probe["joint"]["d_h2_d_mid"]>0
    assert probe["detach"]["d_h2_d_projection"]==0 and probe["detach"]["d_h2_d_mid"]==0
    np.testing.assert_allclose([v["h2"] for v in probe.values()],probe["joint"]["h2"],rtol=0,atol=1e-6)
    score={}
    for a,name in enumerate(extra["studies"]):
        axes=np.flatnonzero(support[a])
        score[str(name)]={}
        for role in ("val","test"):
            rr=np.flatnonzero((study[i]==a)&(pred["split"]==role))
            groups=pred["group_id"][rr]; role_scores={}
            pairs=[(key,"end_rna") for key in ("direct_rna","common_rna","source_rna")]
            pairs += [(arm+"_"+tag+"_rna","mid_rna" if tag=="mid" else "end_rna")
                      for arm in ARMS for tag in ("mid","open","skip","swap","restart")]
            for key, target in pairs:
                err=pred[key][np.ix_(rr,axes)]-pred[target][np.ix_(rr,axes)]
                valid=np.isfinite(err).all(axis=1)
                mse=np.mean(err[valid]**2,axis=1)
                by={str(g):float(np.sqrt(mse[groups[valid]==g]).mean()) for g in np.unique(groups[valid])}
                role_scores[key]=dict(by_pool=by,macro=float(np.mean(list(by.values()))) if by else None,
                                      n=int(valid.sum()))
            score[str(name)][role]=role_scores
    np.savez_compressed(args.out/"weights.npz",**weights)
    np.savez_compressed(args.out/"predictions.npz",**pred)
    summary=dict(parent_hash=parent_sha,static_archive_hash=file_hash(args.static),edge_features_hash=file_hash(args.edges),
                 seed=SEED,rank=RANK,full_batch=True,warm_steps=WARM,branch_steps=STEPS,ramp_steps=RAMP,lr=LR,
                 objectives=["static_reconstruction","paired_one_edge_flow_matching","one_step_rna","open_two_step_rna"],
                 initial_hash=fingerprint(initial),common_fork_hash=fingerprint(fork),
                 shared_training_indices_hash=fingerprint({k:v.cpu().numpy() for k,v in index.items()}),
                 static_rows={r:int((bags["split"]==r).sum()) for r in ("train","val","test")},
                 shared_fork_gradient_probe=probe,arm_diagnostics=reports,by_study=score)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("static","parent","edges","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--batch",type=int,default=16)
    main(p.parse_args())
