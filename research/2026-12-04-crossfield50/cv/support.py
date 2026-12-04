"""Test named, observed functional coordinates against diagonal support and training noise."""
import hashlib
import json
import sys
from itertools import combinations,product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from study import load,by_stage,probes,center,queries


PDO=Path("/root/autodl-tmp/lcw_crossfield50.IxYJUeap/PDO-input.npz")
METHODS=("common","ordinary","cross","clip","shrink","shrink_clip")


def ridge(x,y):
    k=x.T@x
    return np.linalg.solve(k+max(np.trace(k)/len(k),1e-8)*.05*np.eye(len(k)),x.T@y)


def training(d,tr,edges,pdo):
    raw=d.rep[tr]
    mu=np.nanmean(raw,2)
    counts=np.isfinite(raw).sum(2)
    # Remove stage-specific baselines exactly as in the first matched-sensor replay.
    stages=d.t[tr]
    stage_avg={t:mu[stages==t].mean(0) for t in np.unique(stages)}
    av=mu-np.stack([stage_avg[t] for t in stages])
    if pdo:
        # Fixed independent, without-replacement permutations per source and drug.
        pseudo=np.empty((*raw.shape[:2],3))
        for i,actual in enumerate(tr):
            for j in range(len(d.actions)):
                row=raw[i,j]
                rng=np.random.default_rng(4701+int(actual)*101+j)
                pseudo[i,j]=rng.choice(row[np.isfinite(row)],3,replace=False)
    else:pseudo=raw
    byread={t:pseudo[stages==t].mean(0) for t in np.unique(stages)}
    centered=center(pseudo-np.stack([byread[t] for t in stages]))
    picks=edges[probes(centered,edges,"replica",min(3,len(edges)))]
    if len(picks)==0:
        empty=np.empty((0,len(d.actions)))
        return picks,empty,empty,np.empty((0,0)),np.empty(0),np.empty(0),stage_avg,byread
    a,b=picks.T
    E=np.eye(len(d.actions))[:,a]-np.eye(len(d.actions))[:,b]
    zbar=av@E
    ordinary=ridge(zbar,center(av))
    if pdo:
        var=np.nanvar(raw,axis=2,ddof=1)
        noise=E.T@(var.mean(0)[:,None]*E)
        noise_mean=E.T@((var/counts).mean(0)[:,None]*E)
        # Probe and scored drugs never overlap; different drug repeats are unpaired.
        cross=ordinary
    else:
        z=centered[:,a]-centered[:,b]
        rawz=raw[:,a]-raw[:,b]
        centered_noise=rawz-rawz.mean(2,keepdims=True)
        noise=np.einsum("nkr,nlr->kl",centered_noise,centered_noise)/(len(tr)*2)
        noise_mean=noise/3
        cross=ridge(np.concatenate([z[:,:,r] for r in range(3)]),
                    np.concatenate([(centered.sum(2)-centered[:,:,r])/2 for r in range(3)]))
    total=zbar.T@zbar/max(len(tr)-len(set(stages)),1)
    val,vec=np.linalg.eigh(total-noise_mean)
    signal=(vec*np.maximum(val,0))@vec.T
    gain=np.linalg.pinv(signal+noise, rcond=1e-8)@signal
    return picks,ordinary,cross,gain,zbar.min(0),zbar.max(0),stage_avg,byread


def predictions(q,ordinary,cross,gain,lo,hi):
    post=q@gain
    return {"common":np.zeros((len(q),cross.shape[1])),"ordinary":q@ordinary,"cross":q@cross,
            "clip":np.clip(q,lo,hi)@cross,"shrink":post@cross,"shrink_clip":np.clip(post,lo,hi)@cross}


def evaluate(name,d):
    order=sorted(range(len(d.actions)),key=lambda i:hashlib.sha256(str(d.actions[i]).encode()).digest())
    pdo=name=="PDO";out={}
    for half in (0,1):
        targets=np.array(order[1-half::2]);pool=np.array(order[half::2])
        edges=np.array(list(combinations(pool,2)))
        rows=[];facts=[];ranges=[];metadata=[]; magnitudes=[]
        for fold,hold in enumerate(combinations(np.unique(d.g),2)):
            held=np.isin(d.g,hold);tr=np.flatnonzero(~held)
            pairs=queries(d,tr,np.flatnonzero(held))
            if not len(pairs):continue
            picked,o,c,g,lo,hi,s,t=training(d,tr,edges,pdo)
            a,b=picked.T;kset=np.unique(picked);lookup={v:h for h,v in enumerate(kset)}
            metadata.append(dict(fold=fold,probes=picked.tolist(),gain_norm=float(np.linalg.norm(g,2)) if g.size else 0.))
            for i,j in pairs:
                if pdo:
                    pred=[]
                    for x in (i,j):
                        samples=[d.rep[x,k][np.isfinite(d.rep[x,k])] for k in kset]
                        vals=np.array(list(product(*samples)))
                        q=vals[:,[lookup[k] for k in a]]-vals[:,[lookup[k] for k in b]]-(s[d.t[x]][a]-s[d.t[x]][b])
                        pred.append(predictions(q,o[:,targets],c[:,targets],g,lo,hi))
                        if x==i:
                            ranges.extend((np.maximum(lo-q,0)+np.maximum(q-hi,0)).ravel().tolist())
                            magnitudes.extend(zip(np.linalg.norm(q,axis=1),np.linalg.norm(np.clip(q@g,lo,hi),axis=1)))
                    real=np.nanmean(d.rep[i,targets],1)-np.nanmean(d.rep[j,targets],1)
                    losses=[]
                    for m in METHODS:
                        # Enumerate each source's independent readings; variance of the difference adds.
                        u=center(pred[0][m]);v=center(pred[1][m])
                        delta=u.mean(0)-v.mean(0)-(real-real.mean())
                        losses.append(2*(delta@delta+u.var(0).sum()+v.var(0).sum())/(len(targets)-1))
                else:
                    q=(d.rep[i]-t[d.t[i]])[a]-(d.rep[i]-t[d.t[i]])[b]
                    v=(d.rep[j]-t[d.t[j]])[a]-(d.rep[j]-t[d.t[j]])[b]
                    ranges.extend((np.maximum(lo-q.T,0)+np.maximum(q.T-hi,0)).ravel().tolist())
                    magnitudes.extend(zip(np.linalg.norm(q.T,axis=1),np.linalg.norm(np.clip(q.T@g,lo,hi),axis=1)))
                    pp=predictions(q.T,o[:,targets],c[:,targets],g,lo,hi)
                    qq=predictions(v.T,o[:,targets],c[:,targets],g,lo,hi)
                    truth=d.rep[i,targets]-d.rep[j,targets]
                    observed=(truth.sum(1,keepdims=True)-truth).T/2
                    losses=[2*np.mean((center(pp[m]-qq[m]-observed)**2).sum(1))/(len(targets)-1) for m in METHODS]
                rows.append(i);facts.append(losses)
        rows=np.array(rows);facts=np.array(facts)
        origins=[np.mean([facts[rows==v].mean(0) for v in np.unique(rows[d.g[rows]==h])],axis=0)
                 for h in np.unique(d.g[rows])]
        absr=np.array(ranges); mm=np.array(magnitudes)
        out[str(half)]={"rmse":dict(zip(METHODS,np.sqrt(np.mean(origins,axis=0)).tolist())),
            "probes":metadata,"scored_actions":len(targets),"origin_rmse":np.sqrt(origins).tolist(),
            "fraction_coordinates_outside_train_range":float(np.mean(absr>1e-10)) if len(absr) else None,
            "max_excess_in_function_units":float(absr.max()) if len(absr) else None,
            "mean_norm_before_after":mm.mean(0).tolist()}
    return out


if __name__=="__main__":
    root=Path(sys.argv[1])
    p=np.load(PDO)
    d=SimpleNamespace(g=p["ids"],t=p["stage"],rep=p["rep"],actions=p["actions"])
    out={s:evaluate(s,load(s)) for s in ("CHLA9","A673")}
    out["PDO"]=evaluate("PDO",d)
    (root/"support.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    for s,tab in out.items():
        for k,v in tab.items():print(s,k,v["rmse"],v["fraction_coordinates_outside_train_range"])
