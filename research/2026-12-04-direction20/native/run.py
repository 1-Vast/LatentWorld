"""Evaluate how RNA direction evidence limits shared population offsets in frozen LatentWorld."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.world.data import Archive
from src.world.model import decoded_rna_mean
from src.world.path_batch import advance
from src.world.trajectory import load_stepper


ARCHIVE = Path("/root/autodl-tmp/lcw_ema_ablation_20261204.QzePYI")
LEVELS = (0., .25, .5, 1.)


def array(x):
    return x.detach().cpu().numpy().astype(float)


def ridge(x, y, train, alpha, radial=False):
    mu, sd = x[train].mean(0), np.maximum(x[train].std(0), .05)
    z = (x-mu)/sd/np.sqrt(x.shape[1])
    gram = z@z[train].T
    if radial:
        distance = ((z**2).sum(1)[:,None]+(z[train]**2).sum(1)-2*gram).clip(0)
        gram = np.exp(-distance/max(np.median(distance[train]),1e-8))
    avg = y[train].mean(0)
    alpha *= max(np.trace(gram[train])/len(train),1e-8)
    return avg+gram@np.linalg.solve(gram[train]+alpha*np.eye(len(train)),y[train]-avg)


def groupscore(pred, target, group, ids):
    return np.mean([np.sqrt(np.mean((pred[rows]-target[rows])**2))
                    for g in np.unique(group[ids]) if len(rows:=ids[group[ids]==g])])


def cap(e, radius=1.):
    return e*min(1.,radius/max(np.linalg.norm(e),1e-12))


def geometry(j, b, w, q, l):
    a = w[:,None]*j@l
    c = a-np.outer(q,q@a)
    _, sa, _ = np.linalg.svd(a,full_matrices=False)
    u, s, vt = np.linalg.svd(c,full_matrices=True)
    # Numerical null spaces are deliberately reported at a fixed relative scale.
    tol = .001 * max(sa[0],1e-12)
    n = vt[np.count_nonzero(s>tol):].T
    ua, singular, _ = np.linalg.svd(a,full_matrices=False)
    basis = ua[:,singular>tol]
    compatible = np.linalg.norm(basis.T@q)
    future = b@l
    offset = future@n
    se = np.linalg.svd(future,compute_uv=False)[0]
    if n.shape[1]:
        _, sb, vb = np.linalg.svd(offset,full_matrices=False)
        top = n@vb[:2].T
        ambiguity = sb[0]/max(se,1e-12)
    else:
        top = n
        ambiguity = 0.
    _, _, unrestricted = np.linalg.svd(future,full_matrices=False)
    return a,c,n,top,unrestricted[:2].T,(n.shape[1],compatible,ambiguity)


def ray_shift(a,c,v,q):
    scale = max(np.linalg.norm(a,2)**2,.00001)
    h = np.eye(a.shape[1])*.05*scale+c.T@c
    dx = np.linalg.solve(h,-c.T@(v-q*(q@v)))
    normal = q@a
    signed = q@(v+a@dx)
    if signed<0 and normal@normal>1e-12:
        free=np.linalg.solve(h,normal)
        dx-=free*signed/max(normal@free,1e-12)
    return cap(dx)


@torch.no_grad()
def fold(study, f, out, joint_audit=None):
    dev="cuda" if torch.cuda.is_available() else "cpu"
    ck=ARCHIVE/"weights"/f"{study}-{f}-71-reconstruct.pt"
    model,_,stats=load_stepper(ck,dev)
    data=Archive(ARCHIVE/"data"/f"{study}-{f}.npz","endpoint")
    panel=np.load(ARCHIVE/"data"/f"{study}.npz")
    world=model.world
    first=np.flatnonzero(data.data["step_index"]==0)
    second=np.flatnonzero(data.data["step_index"]==1)
    assert np.array_equal(data.data["trajectory_id"][first],data.data["trajectory_id"][second])
    names={f"{study}/{d}/{g}":i for i,(d,g) in enumerate(zip(panel["donor"],panel["culture"]))}
    index=np.array([names[key] for key in data.data["trajectory_id"][first]])
    group=panel["culture"][index]
    role=data.splits[first]
    tr,va,te=[np.flatnonzero(role==s) for s in ("train","val","test")]
    for tag,rows in zip(("train","val","test"),(tr,va,te)):
        assert set(index[rows])==set(panel[f"{tag}_{f}"])
    batch0=data.batch(first,stats,dev,24)
    batch1=data.batch(second,stats,dev,24)
    initial=world.initial_state(batch0["source"])
    middle=advance(model,initial,batch0,"pretreatment")
    true_middle=world.state_mean(world.initial_state(batch1["source"]))
    discrepancy=array(true_middle-world.state_mean(middle))
    def decode(state):
        return array(stats.inverse(decoded_rna_mean(world,state)))
    def forward(e):
        delta=torch.as_tensor(e,device=dev,dtype=middle["z"].dtype)
        state=dict(middle,z=middle["z"]+middle["valid"][...,None]*delta[:,None,:])
        return np.stack((decode(state),decode(advance(model,state,batch1,"pretreatment"))),axis=1)
    x=array(stats.inverse(batch0["source"]["x"]))
    obs=array(batch0["source"]["valid"])
    x=(x*obs[:,:,None]).sum(1)/obs.sum(1,keepdims=True)
    origin=decode(initial)
    d=middle["z"].shape[-1]
    base=forward(np.zeros((len(index),d)))
    old=np.load(ck.with_suffix(".npz"))
    match={i:k for k,i in enumerate(old["test_indices"])}
    check=float(np.max(abs(base[te]-old["open"][[match[i] for i in index[te]]])))
    assert check<5e-5,check
    true=panel["full"][index].astype(float)
    # Held future RNA is used only by scoring. No deployable correction depends on it.
    err=discrepancy[tr]-discrepancy[tr].mean(0)
    cov=err.T@err/len(err)
    L=np.linalg.cholesky(.90*cov+.10*np.eye(d)*max(cov.trace()/d,1e-6))
    mem=ridge(x,discrepancy,tr,.5)-discrepancy[tr].mean(0)
    white=np.linalg.solve(L,mem.T).T
    grads=[]
    for j in range(d):
        e=np.zeros((len(index),d));e[:,j]=.01
        grads.append((forward(e)-forward(-e))/.02)
    J=np.stack(grads,axis=-1)
    y=true[:,1:]-true[:,:-1]
    mean=y[tr,0].mean(0); scale=np.maximum(y[tr,0].std(0),.025)
    order=np.argsort(-abs(mean/scale),kind="stable")
    stage=base[:,0]-origin
    swap=np.arange(len(index))
    for irole in (tr,va,te):
        for g in np.unique(group[irole]):
            rows=irole[group[irole]==g]; swap[rows]=np.roll(rows,1)
    diagnostics={}; predicted={}; offsets={}; anchor_ids=order[:16]
    for k in (4,16,128):
        ix=order[:k];w=1/scale[ix];q=mean[ix]*w;q/=np.linalg.norm(q)
        info=[]; outmap={}
        for i in range(len(index)):
            a,c,n,top,free,meta=geometry(J[i,0,ix],J[i,1],w,q,L)
            info.append(meta)
            if k!=16: continue
            vec=w*stage[i,ix]
            direction=ray_shift(a,c,vec,q)
            reverse=ray_shift(a,c,vec,-q)
            m=white[i]
            memdir=lambda cols,v: cap(cols@(cols.T@v))
            novel=memdir(top,m)
            co=memdir(top,white[swap[i]])
            rng=np.random.default_rng(20261204)
            basis=np.linalg.qr(n.T@rng.normal(size=(d,2)))[0] if n.shape[1] else np.empty((0,0))
            random=memdir(n@basis,m)
            shrink=array(world.state_mean(initial)[i]-world.state_mean(middle)[i])
            shrink=np.linalg.solve(L,shrink)
            same_norm=shrink*(np.linalg.norm(direction)/max(np.linalg.norm(shrink),1e-12))
            for name,u in dict(direction=direction,reverse=reverse,shrink=same_norm,
                        memory=novel,joint=direction+novel,swapped_joint=direction+co,
                        free_memory=memdir(free,m),random_joint=direction+random).items():
                outmap.setdefault(name,[]).append(L@u)
        diagnostics[str(k)]=np.array(info)
        if k==16: offsets={n:np.stack(v) for n,v in outmap.items()}
    for name,v in offsets.items():
        predicted[name]=np.stack([base if strength==0 else forward(strength*v) for strength in LEVELS])
    baseline={};selected={}
    for kernel in (False,True):
        for alpha in (.01,.1,1.,10.):
            yy=ridge(x,true[:,2],tr,alpha,kernel)
            baseline[kernel,alpha]=yy
    selected_direct=min(baseline,key=lambda t:groupscore(baseline[t],true[:,2],group,va))
    if joint_audit is not None:
        joint_audit(study,f,out,forward,x,true,base,group,panel["donor"][index],tr,va,te,
                    index,J,L,discrepancy,anchor_ids,mean,scale,offsets["direction"],selected_direct,swap)
    outputs={"base":base[te,1],"direct":baseline[selected_direct][te],"common":np.repeat(true[tr,2].mean(0)[None],len(te),axis=0)}
    for name,pred in predicted.items():
        scores=[groupscore(v[:,1],true[:,2],group,va) for v in pred]
        selected[name]=int(np.argmin(scores))
        outputs[name]=pred[selected[name],te,1]
        outputs[name+"_full"]=pred[-1,te,1]
    # Fix joint strength for matched swap, no-writing and random-direction controls.
    for name in ("direction","memory","swapped_joint","random_joint"):
        outputs[name+"_matched"]=predicted[name][selected["joint"],te,1]
    delta=offsets["joint"];test=forward(.5*delta)
    lin=np.einsum("nstg,ng->nst",J,delta)*.5
    linearity=np.linalg.norm((test-base)-lin,axis=2)/np.maximum(np.linalg.norm(test-base,axis=2),1e-9)
    qq=mean[anchor_ids]/scale[anchor_ids];qq/=np.linalg.norm(qq)
    def cosine(p):
        v=(p-origin)[:,anchor_ids]/scale[anchor_ids]
        return (v@qq)/np.maximum(np.linalg.norm(v,axis=1),1e-9)
    np.savez_compressed(out/f"{study}-{f}.npz",**outputs,truth=true[te,2],
             true_mid=true[te,1],stage_base=base[te,0],stage_dir=predicted["direction"][-1,te,0],
             cos_origin=cosine(base[:,0])[te],cos_dir=cosine(predicted["direction"][-1,:,0])[te],
             group=group[te],rows=index[te],linear_error=linearity[te],
             **{"geometry"+k:v[te] for k,v in diagnostics.items()})
    np.savez_compressed(out/f"fit-{study}-{f}.npz",cov=L,mean=mean,scale=scale,markers=order,
             train_x=x[tr],train_discrepancy=discrepancy[tr],train_target=true[tr,2],train=index[tr],
             validation=index[va],test=index[te],direction_geometry=J[te],**{n+"shift":v[te] for n,v in offsets.items()})
    (out/f"{study}-{f}.json").write_text(json.dumps(dict(parent=str(ck),native_max_error=check,
              selected=selected,selected_direct=selected_direct,d=d)))
    print(study,f,len(te),check,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);p.add_argument("--study",choices=("cuomo","jerber"))
    p.add_argument("--fold",type=int);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False
    for s in ([args.study] if args.study else ["cuomo","jerber"]):
        for f in ([args.fold] if args.fold is not None else range(5)):
            fold(s,f,args.out)
