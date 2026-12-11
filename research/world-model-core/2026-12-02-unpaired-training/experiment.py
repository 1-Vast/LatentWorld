"""Zero cell anchors. Only separate group-marginal measurements enter fitting."""
import hashlib
import json
import socket
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from scipy.special import softmax

HERE=Path(__file__).resolve().parent
SEEDS=(7,29,97)
GROUPS=("exp3","exp10")
PATHS=((1,2),(2,3),(1,3))
RIDGE=.015


def permute(degree,seed):
    rng=np.random.default_rng(seed)
    out=np.arange(len(degree))
    for pool in np.array_split(np.argsort(degree,kind="stable"),6):
        rand=rng.permutation(pool)
        out[rand]=np.roll(rand,1)
    return out


def simplex(x):
    u=-np.sort(-x,axis=1)
    bounds=(u.cumsum(1)-1)/np.arange(1,x.shape[1]+1)
    ix=(u>bounds).sum(1)-1
    return np.maximum(x-bounds[np.arange(len(x)),ix,None],0)


def operator(histories, constrained=True):
    src=np.concatenate([h[:-1] for h in histories])
    dst=np.concatenate([h[1:] for h in histories])
    gram=src.T@src/len(src)+RIDGE*np.eye(src.shape[1])
    rhs=src.T@dst/len(src)+RIDGE*np.eye(src.shape[1])
    start=np.linalg.solve(gram,rhs)
    if not constrained:
        return start
    rate=1/np.linalg.norm(gram,2)
    value=simplex(start)
    for _ in range(1500):
        new=simplex(value-rate*(gram@value-rhs))
        if abs(new-value).max()<1e-12:
            break
        value=new
    assert value.min()>=0 and np.allclose(value.sum(1),1)
    return value


def align(a,train,degree,mode,seed):
    order=permute(degree,seed) if "random" in mode else np.arange(len(degree))
    ac=a[:,:,order]
    if "reverse" in mode:
        ac=ac[::-1]
    am=ac.mean((0,1)); ast=np.maximum(.05,ac.std((0,1)))
    rc=train.mean((0,1)); rs=np.maximum(.05,train.std((0,1)))
    mapped=(ac-am)*rs/ast+rc
    if "strata" in mode:
        mapped+=.5*(train.mean(1)-mapped.mean(1))[:,None,:]
    return mapped


def project_fit(train,seed):
    flat=train.reshape(-1,train.shape[-1])
    mu=flat.mean(0); scale=np.maximum(.05,flat.std(0))
    z=(flat-mu)/scale
    basis=np.linalg.svd(z,full_matrices=False)[2][:8].T
    def enc(x):
        return (x-mu)/scale@basis
    centers,_=kmeans2(enc(flat),6,iter=45,minit="++",seed=seed)
    distances=cdist(enc(flat),centers,"sqeuclidean")
    t=max(np.median(distances.min(1)),.1)
    def hist(group,means=False):
        points=group.mean(0,keepdims=True) if means else group
        return softmax(-cdist(enc(points),centers,"sqeuclidean")/t,axis=1).mean(0)
    weights=softmax(-distances/t,axis=1)
    decoder=(weights.T@flat)/weights.sum(0)[:,None]
    return hist,decoder


def retrieval(train,a,held,windows,degree):
    # Window centers have no access to the RNA sample being assigned.
    center=train.mean((0,1))
    scale=np.maximum(.05,train.std((0,1)))
    refs=[(held[g][j].mean(0)-center)/scale for g,j in windows]
    tr=np.array([j for _,j in windows])
    def score(order):
        av=a[:,:,order]
        rows=(av.mean(1)-av.mean((0,1)))/np.maximum(.05,av.std((0,1)))
        similarity=1-cdist(refs,rows,"cosine")
        correct=similarity[np.arange(len(tr)),tr]
        wrong=similarity.copy()
        wrong[np.arange(len(tr)),tr]=-np.inf
        return float(np.mean(similarity.argmax(1)==tr)),float(np.mean(correct-wrong.max(1))),similarity
    acc,margin,sim=score(np.arange(len(degree)))
    null=[score(permute(degree,1600+i))[:2] for i in range(100)]
    return {"queries":[[g,j] for g,j in windows],"cosine":sim.tolist(),"accuracy":acc,"margin":margin,
        "null_accuracy_mean":float(np.mean(np.asarray(null)[:,0])),"null_margin_mean":float(np.mean(np.asarray(null)[:,1])),
        "null_margin_ge_true":int(np.sum(np.asarray(null)[:,1]>=margin))}


def one(seed,data,held_change=False,reverse_cells=False):
    x,lib,age,a,degree,ages=[data[k] for k in ["x","lib","age","a","degree","ages"]]
    a=a[:,::-1,:] if reverse_cells else a
    train=[x[(lib=="exp1")&(age==w)] for w in ages[:3]]
    rng=np.random.default_rng(seed)
    count=min(map(len,train))
    sampled=np.stack([v[rng.choice(len(v),count,replace=False)] for v in train])
    held={g:[x[(lib==g)&(age==w)] for w in ages] for g in GROUPS}
    if held_change:
        for v in held.values():
            v[3]=v[3]+17 # No origins in this comparison use window four.
    hist,decoder=project_fit(sampled,seed)
    raw=np.stack([v.mean(0) for v in train])
    rh=np.array([hist(v) for v in train])
    avg_hist=np.array([hist(v,True) for v in train])
    source,target=raw[:-1],raw[1:]
    dx=source-source.mean(0)
    def direct(q):
        return target.mean(0)+(q-source.mean(0))@dx.T@np.linalg.solve(dx@dx.T+3*np.eye(2),target-target.mean(0))
    base={"population":operator([rh]),"mean_only":operator([avg_hist]),"free":operator([rh],False),
          "wrong_rna_order":operator([rh[::-1]])}
    modes=["graph","graph_strata","random","random_strata","graph_strata_reverse","graph_strata_first","graph_strata_last"]
    for mode in modes:
        sub=a[:,:32] if "first" in mode else a[:,32:] if "last" in mode else a
        z=align(sub,sampled,degree,mode,seed)
        base[mode]=operator([rh,np.array([hist(v) for v in z])])
    pred={}
    truth=np.stack([[held[g][end].mean(0) for start,end in PATHS] for g in GROUPS])
    for arm in ["persist","last_train","drift","direct",*base]:
        forecasts=[]
        for g in GROUPS:
            group_preds=[]
            for start,end in PATHS:
                state=held[g][start]
                current=state.mean(0)
                if arm=="last_train":
                    current=raw[-1]
                elif arm=="drift":
                    current=current+(end-start)*(raw[-1]-raw[0])/2
                elif arm=="direct":
                    for _ in range(end-start):
                        current=direct(current)
                elif arm in base:
                    p=hist(state,arm=="mean_only")
                    q=p@np.linalg.matrix_power(base[arm],end-start)
                    current=current+(q-p)@decoder
                group_preds.append(current)
            forecasts.append(group_preds)
        pred[arm]=np.array(forecasts)
    windows=[(g,j) for g in GROUPS for j in range(3) if len(held[g][j])>=16]
    return pred,truth,retrieval(sampled,a,held,windows,degree),{k:v for k,v in base.items()}


def main():
    with np.load(HERE/"fly.npz") as f:
        data=dict(f)
    archive={}; attempts=[]; diag=[]
    for seed in SEEDS:
        pred,truth,ret,ops=one(seed,data)
        archive["truth"]=truth
        diag.append(ret)
        for name,matrix in ops.items():
            archive[f"op_{seed}_{name}"]=matrix
        for name,val in pred.items():
            archive[f"pred_{seed}_{name}"]=val
            rmse=np.sqrt(np.mean((val-truth)**2,axis=-1))
            attempts.append({"seed":seed,"arm":name,"rmse":rmse.tolist()})
    base,truth,_,_=one(SEEDS[0],data)
    fut,future,_,_=one(SEEDS[0],data,held_change=True)
    shuffled,_,_,_=one(SEEDS[0],data,reverse_cells=True)
    maxleak=max(float(abs(fut[k]-v).max()) for k,v in base.items())
    maxrow=max(float(abs(shuffled[k]-base[k]).max()) for k in base if "first" not in k and "last" not in k)
    assert maxleak==0 and maxrow<1e-10 and abs(future-truth).max()>16
    result={"host":socket.gethostname(),"input_sha256":hashlib.sha256((HERE/"fly.npz").read_bytes()).hexdigest(),
        "seeds":list(SEEDS),"groups":GROUPS,"paths":PATHS,"scores":attempts,"alignment":diag,
        "heldout_future_change_max_prediction_change":maxleak,"within_window_row_order_max_prediction_change":maxrow}
    np.savez_compressed(HERE/"predictions.npz",**archive)
    (HERE/"scores.json").write_text(json.dumps(result,indent=2))
    for name in base:
        print(name,np.mean([row["rmse"] for row in attempts if row["arm"]==name],axis=(0,1)).round(6))
    print("align",[(r["accuracy"],r["margin"],r["null_margin_ge_true"]) for r in diag])


if __name__=="__main__":
    main()
