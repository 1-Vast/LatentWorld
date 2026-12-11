"""Evaluate RNA-defined drug actions with identical probe budgets for the direct and state-conditioned heads."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist


def partitions(names,k):
    order=sorted(range(len(names)),key=lambda i:hashlib.sha256(("action/test/"+str(names[i])).encode()).digest())
    return [np.array(order[j::k],int) for j in range(k)]


def kernel(x,q,rbf):
    if rbf:
        d=cdist(x,x,"sqeuclidean")
        width=np.median(d[d>1e-9]) if (d>1e-9).any() else 1.
        return np.exp(-d/width),np.exp(-cdist(q,x,"sqeuclidean")/width)
    mean=x.mean(0);a=x-mean;r=q-mean
    scale=max(np.square(a).sum()/len(a),1e-7)
    return a@a.T/scale,r@a.T/scale


def solve(gram,cross,v):
    train=gram.mean(0); q=cross.mean(1,keepdims=True)
    g=gram-train[:,None]-train[None,:]+train.mean()
    c=cross-q-train[None,:]+train.mean()
    evals,evecs=np.linalg.eigh((g+g.T)*.5)
    a=c@evecs;w=evecs.T@(v-v.mean())
    return {l:v.mean()+a@(w/(np.maximum(evals,0)+l)) for l in (.05,.5,5.)}


def make(d,train,test,ta,va):
    x=d["x"].astype(float); delta=d["y"]-x[:,None,:]; truth=d["target"]
    avail=np.isfinite(delta[:,:,0])
    # Rank prospective reference lines by calibration-set coverage. Only the four reference
    # profiles for a requested drug are consumed. No target response enters their choice.
    ordered=sorted(train,key=lambda a:(-avail[a,ta].sum(),d["units"][a]))
    anchors={a:[i for i in ordered if avail[i,a]][:4] for a in set(ta)|set(va)}
    if min(map(len,anchors.values()))<4:return
    held_anchors=set(sum(anchors.values(),[]))
    train=np.array([i for i in train if i not in held_anchors],int)
    if len(train)<4:return
    summaries={a:delta[anchors[a],a] for a in anchors}
    scale=max(1e-8,np.median(cdist(x[train],x[train],"sqeuclidean")))
    def feature(rows,acts):
        li=np.repeat(rows,len(acts));ac=np.tile(acts,len(rows))
        common=np.stack([summaries[a].mean(0) for a in ac])
        allref=np.stack([summaries[a].reshape(-1) for a in ac])
        dist=np.stack([np.square(x[anchors[a]]-x[i]).sum(1)/scale for i,a in zip(li,ac)])
        weight=np.exp(-(dist-dist.min(1,keepdims=True))/.2)
        weight/=weight.sum(1,keepdims=True)
        update=np.stack([w@summaries[a] for a,w in zip(ac,weight)])-common
        signed=[];positive=[]
        for i,a in zip(li,ac):
            ref=x[anchors[a]]; z=ref-ref.mean(0); gram=z@z.T
            w=.25+np.linalg.solve(gram+.10*max(gram.trace()/4,1e-7)*np.eye(4),z@(x[i]-ref.mean(0)))
            w=w+(1.-w.sum())/4
            pos=np.maximum(w,0);pos/=pos.sum()
            signed.append(w@summaries[a]);positive.append(pos@summaries[a])
        return dict(li=li,ac=ac,x=x[li],common=common,allref=allref,dist=dist,update=update,
                    signed=np.stack(signed)-common,positive=np.stack(positive)-common)
    t=feature(train,ta);v=feature(test,va)
    ok=np.isfinite(truth[t["li"],t["ac"]]);t={k:a[ok] for k,a in t.items()}
    yt=truth[t["li"],t["ac"]]
    if len(yt)<8:return
    size=len(test),len(va)
    rot=(np.arange(len(test))+1)%len(test)
    alt=v["update"].reshape(*size,-1)[rot].reshape(v["update"].shape)
    actual=delta[v["li"],v["ac"]]-v["common"]
    valid=np.isfinite(actual[:,0])
    tractual=delta[t["li"],t["ac"]]-t["common"]
    tv=np.isfinite(tractual[:,0])
    # All direct and operational heads see full reference RNA, target baseline RNA
    # and pairwise reference distances. Compare unconstrained linear/RBF interactions.
    for rbf in (False,True):
        kx,cx=kernel(t["x"],v["x"],rbf)
        ka,ca=kernel(t["allref"],v["allref"],rbf)
        kd,cd=kernel(t["dist"],v["dist"],rbf)
        g=kx+ka+kx*ka+kd+kd*ka
        c=cx+ca+cx*ca+cd+cd*ca
        for l,q in solve(g,c,yt).items():
            yield ("direct",rbf,l),q.reshape(size)
        for mode,qq in (("state",v["update"]),("skip",np.zeros_like(alt)),("wrong background",alt)):
            ku,cu=kernel(t["update"],qq,rbf)
            for l,q in solve(g+ku,c+cu,yt).items():
                yield (mode,rbf,l),q.reshape(size)
        for mode in ("signed","positive"):
            ku,cu=kernel(t[mode],v[mode],rbf)
            for l,q in solve(g+ku,c+cu,yt).items():
                yield (mode,rbf,l),q.reshape(size)
        if tv.sum()>=8:
            ku,cu=kernel(tractual[tv],np.nan_to_num(actual),rbf)
            for l,q in solve(g[tv][:,tv]+ku,c[:,tv]+cu,yt[tv]).items():
                yield ("measured",rbf,l),np.where(valid,q,np.nan).reshape(size)
    means=[np.mean(yt[t["ac"]==a]) if (t["ac"]==a).any() else yt.mean() for a in va]
    yield ("common",False,1.),np.broadcast_to(means,size)
    rr=np.sqrt(np.square(delta[v["li"],v["ac"]]-v["common"]-v["update"]).mean(1))
    rc=np.sqrt(np.square(delta[v["li"],v["ac"]]-v["common"]).mean(1))
    yield ("RNA own",False,1.),rr.reshape(size)
    yield ("RNA common",False,1.),rc.reshape(size)


def score(y,z):
    mask=np.isfinite(y)&np.isfinite(z)
    good=mask.sum(1)>=2
    yy=np.where(mask,y,-np.inf);zz=np.where(mask,z,-np.inf)
    ties=mask&np.isclose(zz,zz.max(1,keepdims=True),atol=1e-10,rtol=0)
    best=yy.max(1)[good]
    utility=np.where(ties,y,0.).sum(1)[good]/ties.sum(1)[good]
    return best-utility


def evaluate(path,endpoint,cold):
    f=np.load(path+".npz");d=dict(f)
    raw=d[endpoint]
    target=np.where(np.isfinite(raw),raw,np.nan)*(1 if endpoint=="sens" else -1.)
    action=np.flatnonzero(np.isfinite(target).sum(0)>=10)
    if len(action)<2 or (cold and len(action)<4):return
    d["target"]=target
    allrows=np.arange(len(target));group=partitions(d["units"],4)
    pairs=partitions(d["actions"][action],2) if cold else [np.arange(len(action))]
    out={};arr={};risk={};oracle={};delta={};ids=[]
    for fo,te in enumerate(group):
        tr=np.setdiff1d(allrows,te)
        for j,idx in enumerate(pairs):
            va=action[idx];ta=np.setdiff1d(action,va) if cold else action
            u,v=partitions(d["units"][tr],2)
            # Development targets and all prospective reference cells belong to
            # the outer training set. In a drug-cold fold, tuning uses its training drugs only.
            val={}
            for a,b in ((tr[u],tr[v]),(tr[v],tr[u])):
                for key,z in make(d,a,b,ta,ta):
                    if key[0] not in ("direct","state","measured","signed","positive"):continue
                    e=score(target[np.ix_(b,ta)],z)
                    if e.size:val.setdefault(key,[]).append(e.mean())
            cfg={w:min((k for k in val if k[0]==w),key=lambda k:np.mean(val[k]))[1:] for w in {k[0] for k in val}}
            if "state" not in cfg:continue
            cfg["wrong background"]=cfg["skip"]=cfg["state"]
            pred={key[0]:z for key,z in make(d,tr,te,ta,va) if key[1:]==cfg.get(key[0],(False,1.))}
            y=target[np.ix_(te,va)]; tag=f"{fo}-{j}/"
            arr[tag+"truth"]=y;arr[tag+"unit"]=d["units"][te];arr[tag+"drug"]=d["actions"][va]
            for k,z in pred.items():arr[tag+k]=z
            for k,z in pred.items():
                if k.startswith("RNA"):
                    delta.setdefault(k,[]).extend(z[np.isfinite(z)].tolist());continue
                e=score(y,z)
                if len(e):out.setdefault(k,[]).extend(e.tolist())
                if "measured" in pred:
                    e=score(np.where(np.isfinite(pred["measured"]),y,np.nan),z)
                    if len(e):oracle.setdefault(k,[]).extend(e.tolist())
                for aa,act in enumerate(va):
                    keep=np.isfinite(z[:,aa])&np.isfinite(y[:,aa])
                    if keep.any():risk.setdefault(k,[]).extend(np.square(z[keep,aa]-y[keep,aa]).tolist())
            ids.extend(d["units"][te].tolist())
    if not arr:return
    name=f"{path}-{endpoint}-{'new' if cold else 'known'}"
    summary=dict(assay=endpoint,eval=name,lines=len(set(ids)),actions=d["actions"][action].tolist(),
                 counts={k:len(v) for k,v in out.items()},regret={k:np.mean(v) for k,v in out.items()},
                 matched_measured_regret={k:np.mean(v) for k,v in oracle.items()},
                 functional_RMSE={k:np.sqrt(np.mean(v)) for k,v in risk.items()},
                 state_RMSE={k:np.mean(v) for k,v in delta.items()})
    Path(name+".json").write_text(json.dumps(summary,indent=2))
    np.savez_compressed(name+"-pred.npz",**arr)
    print(name,summary["lines"],summary["counts"],summary["regret"],flush=True)


if __name__=="__main__":
    for name in sys.argv[1:]:
        for endpoint in ("PRISM_AUC","GDSC_AUC","sens"):
            for cold in (False,True):evaluate(name,endpoint,cold)
