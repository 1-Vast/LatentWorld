"""Predict two observable next queries and compose the same shift on saved states."""

from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


RANK = 2


def center(y):
    return y-y.mean(-1, keepdims=True)


def ridge(x, y):
    gram = x @ x.T
    scale = max(float(np.mean(np.diag(gram))), 1e-10)
    return x.T @ np.linalg.solve(gram+scale*np.eye(len(x)), y)


def encode_horizon(train, coord, h):
    n, steps, rank = coord.shape
    look = steps+1-h
    x = train[:, :look].reshape(n*look,-1)
    y = coord[:,h-1:].reshape(n*look,rank)
    return ridge(x,y)


def readout(train_coord, targets):
    rank=train_coord.shape[-1]
    return ridge(train_coord.reshape(-1,rank),targets.reshape(-1,targets.shape[-1]))


def prepare_basis(c, size):
    _, singular, axes = np.linalg.svd(c, full_matrices=False)
    return axes[:size].T, singular[:size]


def data_basis(y, used, size):
    t = y[:,:,used]
    c = center(t-t.mean(0,keepdims=True))
    vectors, singular = prepare_basis(c.reshape(-1,len(used)),size)
    return c@vectors, vectors, singular


def query(near, far):
    return np.stack((near,far),axis=1)


def step(z, transport):
    return query(z[:,1], z.reshape(len(z),-1)@transport)


def rollout(z, transport, count):
    states = [z]
    for _ in range(1,count):
        states.append(step(states[-1],transport))
    return np.stack(states,axis=1)


def decode(axis, y, mean):
    return mean + axis@y


def query_arms(train, coord, obs, mean, targets):
    one,two,three = (encode_horizon(train,coord,t) for t in (1,2,3))
    reader = readout(coord, targets)
    ztrain = coord[:,:2].reshape(len(coord),-1)
    move = ridge(ztrain,coord[:,2])
    shuffle_move=ridge(ztrain,np.roll(coord[:,2],1,axis=0))
    source = query(obs[:,0]@one,obs[:,0]@two)
    fresh = query(obs[:,1]@one,obs[:,1]@two)
    whole = rollout(source,move,3)
    cut = whole[:,1].copy()
    with_obs = rollout(fresh,move,2)
    far_only = rollout(query(cut[:,0],fresh[:,1]),move,2)
    swap_obs = rollout(cut+(fresh-cut)[::-1],move,2)
    swap_inc = rollout(query(cut[:,0],cut[:,0]+(cut[:,1]-cut[:,0])[::-1]),move,2)
    skip_inc = rollout(query(cut[:,0],cut[:,0]),move,2)
    methods={
        "shift":whole[:,:,0],
        "shift_swap_increment":np.concatenate((whole[:,:1,0],swap_inc[:,:,0]),axis=1),
        "shift_skip_increment":np.concatenate((whole[:,:1,0],skip_inc[:,:,0]),axis=1),
        "shift_shuffled_transition":rollout(source,shuffle_move,3)[:,:,0],
        "shift_observed":np.concatenate((whole[:,:1,0],with_obs[:,:,0]),axis=1),
        "shift_update_far_only":np.concatenate((whole[:,:1,0],far_only[:,:,0]),axis=1),
        "shift_swap_observation":np.concatenate((whole[:,:1,0],swap_obs[:,:,0]),axis=1),
        "query_direct":np.stack([obs[:,0]@rule for rule in (one,two,three)],axis=1),
        "query_direct_observed":np.stack([obs[:,0]@one,obs[:,1]@one,obs[:,1]@two],axis=1),
    }
    np.testing.assert_array_equal(whole[:,1:,0],whole[:,:-1,1])
    w=dict(one=one,two=two,three=three,move=move,shuffled_move=shuffle_move,reader=reader,
           source=source,fresh=fresh,open=whole,updated=with_obs,update_far=far_only,
           swap_obs=swap_obs,swap_increment=swap_inc,skip_increment=skip_inc)
    return {k:decode(v,reader,mean) for k,v in methods.items()},w


def markov_arms(train,coord,obs,mean,targets):
    n,s,r=coord.shape
    enc=encode_horizon(train,coord,1)
    head=readout(coord,targets)
    exp_states=coord[:,:-1].reshape(-1,r)
    move=ridge(exp_states,coord[:,1:].reshape(-1,r))
    p=obs[:,0]@enc
    open=np.stack((p,p@move,p@move@move),axis=1)
    q=obs[:,1]@enc
    updated=np.stack((p,q,q@move),axis=1)
    return {"query_markov4":decode(open,head,mean),"query_markov4_observed":decode(updated,head,mean)}, \
           dict(markov_enc=enc,markov_move=move,markov_reader=head,markov_initial=p,markov_observed=q)


def rna_arms(train,obs,mean,targets):
    base,_=prepare_basis(train.reshape(-1,train.shape[-1]),4)
    z=train@base
    t=obs@base
    move=ridge(z[:,:-1].reshape(-1,4),z[:,1:].reshape(-1,4))
    head=readout(z[:,1:],targets)
    s=t[:,0]@move
    p=np.stack((s,s@move,s@move@move),axis=1)
    q=t[:,1]@move
    measured=np.stack((s,q,q@move),axis=1)
    return {"rna_pca4":decode(p,head,mean),"rna_pca4_observed":decode(measured,head,mean)}, \
           dict(rna_basis=base,rna_move=move,rna_reader=head,rna_initial=t[:,0],rna_observed=t[:,1])


def calibrate(x,y,tr,te,used):
    ref=x[tr].mean(0)
    train0=x[tr]-ref
    scale=np.maximum(np.sqrt(np.mean(train0**2,axis=(0,1))),.3)
    train=train0/scale
    obs=(x[te]-ref)/scale
    mean=y[tr].mean(0)
    targets=center(y[tr]-mean)
    coord2,basis2,sing2=data_basis(y[tr],used,RANK)
    coord4,basis4,sing4=data_basis(y[tr],used,4)
    out,weights=query_arms(train,coord2,obs,mean,targets)
    aux,b=markov_arms(train,coord4,obs,mean,targets)
    out.update(aux)
    weights.update(b)
    aux,b=rna_arms(train,obs,mean,targets)
    out.update(aux)
    weights.update(b)
    direct=np.stack([ridge(train[:,0],targets[:,i]) for i in range(len(mean))])
    z=np.einsum("ng,sgd->nsd",obs[:,0],direct)
    with_obs=np.concatenate([obs[:,0],obs[:,1]],axis=1)
    train_obs=np.concatenate([train[:,0],train[:,1]],axis=1)
    d_obs=[ridge(train_obs,targets[:,i]) for i in (1,2)]
    do=np.stack([z[:,0],*(with_obs@w for w in d_obs)],axis=1)
    out.update(common=np.broadcast_to(mean,(len(te),*mean.shape)),rna_direct=mean+z,rna_direct_observed=mean+do)
    weights.update(ref=ref,scale=scale,mean=mean,query_basis=basis2,query_basis4=basis4,used=used,
                   query_singular=sing2,query_singular4=sing4,full_direct=direct,full_direct_obs=np.stack(d_obs))
    return out,weights


def losses(pred,truth):
    e=center(pred-truth)
    shrink=2*e.shape[-1]/(e.shape[-1]-1)
    square=shrink*np.mean(e*e,axis=-1)
    between=(e[:,0]-e[:,1])**2
    tied=np.isclose(pred,pred.max(-1,keepdims=True),atol=1e-12,rtol=0)
    regret=truth.max(-1)-(tied*truth).sum(-1)/tied.sum(-1)
    return square,shrink*between.mean(-1),regret


def official_winners(reps):
    hits=np.isclose(reps,reps.max(axis=-2,keepdims=True),atol=1e-12,rtol=0)
    stable=(hits.sum(-2)==1).all(-1)
    index=hits.argmax(-2)
    return stable&(index==index[...,:1]).all(-1),index[...,0]


def score(pred,reps,held,selected):
    p=pred[...,selected]
    yf=reps[held][...,selected,:]
    target=yf.mean(axis=-1)
    sq,db,reg=losses(p,target)
    stable,index=official_winners(yf)
    opposite=stable[:,0]&stable[:,1]&(index[:,0]!=index[:,1])
    # Strict joint success requires a unique feasible winner on both predictions.
    distinct,chosen=official_winners(p[...,None])
    correct=distinct & (chosen==index)
    return dict(pair_rmse=np.sqrt(sq.mean((0,1))),double_rmse=np.sqrt(db.mean(0)),regret=reg.mean((0,1)),
        opposite=opposite.sum(0), strict=(correct[:,0]&correct[:,1]&opposite).sum(0),
        regrets_by_lineage={int(j):reg[held==j].mean(0) for j in np.unique(held)})


def partition(drugs):
    pick=sorted(range(len(drugs)),key=lambda i:hashlib.sha256(drugs[i].encode()).digest())
    named=[i for i,d in enumerate(drugs) if any(s.lower() in d.lower() for s in ("PFI-4","FX-11"))]
    held=np.array(sorted(set(pick[:len(pick)//3]+named)))
    used=np.setdiff1d(np.arange(len(drugs)),held)
    return used,held,named


def run(path,out):
    out.mkdir(exist_ok=True,parents=True)
    with np.load(path,allow_pickle=False) as p:
        x,reps,labels,groups,stages=(p[k] for k in ("rna","replicates","actions","lineages","stages"))
    y=reps.mean(axis=-1)
    queries,held_queries,pair=partition(labels)
    assert x.shape[1]==4 and y.shape[1]==3
    held=np.array(list(combinations(range(len(x)),2)))
    predictions={}
    invariants=[]
    for k,te in enumerate(held):
        tr=np.setdiff1d(np.arange(len(x)),te)
        p,f=calibrate(x,y,tr,te,queries)
        if k==0:
            baseline=p["shift"]
            altered=y.copy()
            altered[te]+=np.random.default_rng(127).normal(0,100,altered[te].shape)
            altered_p,_=calibrate(x,altered,tr,te,queries)
            for name,val in p.items():
                np.testing.assert_array_equal(altered_p[name],val)
            altered=y.copy()
            altered[...,held_queries]+=np.random.default_rng(128).normal(0,100,altered[...,held_queries].shape)
            _,w=calibrate(x,altered,tr,te,queries)
            for name in ("one","two","move","query_basis","open","updated"):
                np.testing.assert_array_equal(w[name],f[name])
            altered=x.copy()
            altered[te,1:]+=99
            altered_p,_=calibrate(altered,y,tr,te,queries)
            np.testing.assert_array_equal(altered_p["shift"],baseline)
            invariants.extend(("held_label_independence","held_drugs_do_not_influence_state",
                               "held_observations_not_read_open_loop"))
        for name,val in p.items():
            predictions.setdefault(name,[]).append(val)
        np.savez_compressed(out/f"fold_{k:02d}.npz",**f,train=tr,held=te)
    predictions={k:np.stack(v) for k,v in predictions.items()}
    selections={"all":np.arange(len(labels)),"held_queries":held_queries}
    if len(pair)==2:
        selections["previous_fixed_pair"]=np.array(pair)
    report={k:{tag:score(v,reps,held,s) for tag,s in selections.items()} for k,v in predictions.items()}
    details=dict(archive=hashlib.sha256(path.read_bytes()).hexdigest(),lineages=groups,stages=stages,folds=len(held),
                 used_queries=labels[queries],held_queries=labels[held_queries],fixed_pair=labels[pair],
                 check=invariants,scores=report)
    np.savez_compressed(out/"predictions.npz",**predictions,held=held,query_ids=queries,held_queries=held_queries,
                        pair=pair,labels=labels,groups=groups,truth=y,reps=reps)
    (out/"scores.json").write_text(json.dumps(details,indent=2,default=encode,allow_nan=False)+"\n")


def encode(v):
    if isinstance(v,(np.ndarray,np.generic)):
        return v.tolist()
    raise TypeError(type(v))


if __name__ == "__main__":
    run(*(Path(s) for s in sys.argv[1:3]))
