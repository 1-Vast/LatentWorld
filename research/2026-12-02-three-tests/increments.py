"""Measure time, composition and unpaired ATAC increments on fixed holdouts."""
import json
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from scipy.special import softmax
from codec import fit
from model import Model, DEFAULT
from run import read, paths
from fly_base import align, operator, permute, project_fit

ROOT=Path(__file__).resolve().parent
CFG={**DEFAULT,"reference":True,"decay":"learned","modes":True,"carry":True}
arrays={}
scores={}


def record(tag,pred,y,group):
    group=np.asarray(group)
    arrays[tag+"_truth"]=y
    arrays[tag+"_group"]=group
    score={}
    for key,val in pred.items():
        arrays[tag+"_p_"+key]=val
        e=np.sqrt(np.mean((val-y)**2,axis=-1))
        by={str(g):float(e[group==g].mean()) for g in np.unique(group)}
        score[key]=dict(macro=float(np.mean(list(by.values()))),by_group=by)
    scores[tag]=score


def clocks(tag,train,x,t_train,t,g,genes,pairs):
    m=Model(train,t_train,genes)
    centers=m.clock.encode(train)[...,1:].mean(0)
    preds={k:[] for k in ("midpoint","interval_only","nearest","beta","known")}
    aids=[]
    for i,j in pairs:
        q=x[:,i]
        interval=t[j]-t[i]
        possible=[t_train[k] for k,l in paths(t_train) if np.isclose(t_train[l]-t_train[k],interval)]
        mid=np.repeat((t_train[0]+t_train[-1])/2,len(q))
        pos=dict(midpoint=mid, interval_only=np.full(len(q),np.mean(possible)) if possible else mid,
                 nearest=t_train[cdist(m.clock.encode(q)[:,1:],centers).argmin(1)],
                 beta=m.phase(q,None,{**CFG,"phase":"rna"},"rna")[:,0],
                 known=np.repeat(t[i],len(q)))
        for k,s in pos.items():
            pred,_=m.advance(q,s[:,None],interval,CFG)
            preds[k].append(pred)
        aids.append([float(t[i]),float(t[j]),len(possible)])
    record(tag,{k:np.stack(v,1) for k,v in preds.items()},x[:,[j for i,j in pairs]],g)
    arrays[tag+"_pairs"]=np.asarray(pairs)
    arrays[tag+"_durations"]=np.asarray(aids)


def phase_tests():
    for n in ("cuomo","jerber"):
        train,x,g,t,genes=read(n,"test")
        clocks(n,train,x,t,t,g,genes,paths(t))
    with np.load(ROOT/"wot.npz") as f:
        for c in ("Dox","2i","serum"):
            def ix(b):
                z=np.flatnonzero((f["condition"]==c)&(f["batch"]==b))
                return z[np.argsort(f["days"][z])]
            a,b=ix("C1"),ix("C2")
            t=f["days"][b]
            keep=np.unique(np.r_[np.arange(0,len(t),2),len(t)-1])
            pp=[(i,j) for i,j in paths(t,4) if i not in keep]
            clocks(c,f["x"][None,a[keep]],f["x"][None,b],t[keep],t,["C2"],f["gene"],pp)


def near(x):
    dist=cdist(x,x)
    pairs=sorted((dist[i,j],i,j) for i in range(len(x)) for j in range(i+1,len(x)))
    seen=set()
    selected=[]
    for d,i,j in pairs:
        if i not in seen and j not in seen:
            selected.append((i,j))
            seen.update((i,j))
    return np.array(selected)


def composition():
    with np.load(ROOT/"development-panels.npz") as p, np.load(ROOT/"jerber.npz") as full, np.load(ROOT/"pop.npz") as cells:
        ids=p["Jerber_rows"]
        use=p["Jerber_split"]!="omit"
        ids=ids[use]
        roles=p["Jerber_split"][use]
        g=p["Jerber_group"][use]
        x=full["mean"][ids]
        draws=cells["draws"][ids]
        variances=cells["var"][ids]
        assert np.isfinite(draws).all() and np.array_equal(cells["counts"][ids],full["counts"][ids])
    tr=roles=="train"
    test=roles=="test"
    raw=draws[tr].reshape(-1,x.shape[-1])
    mu=raw.mean(0); sd=np.maximum(.1,raw.std(0))
    pc=np.linalg.svd((raw-mu)/sd,full_matrices=False)[2][:8].T
    zz=(draws-mu)/sd@pc
    cent,_=kmeans2(zz[tr].reshape(-1,8),6,iter=40,minit="++",seed=19)
    distances=cdist(zz.reshape(-1,8),cent,"sqeuclidean").reshape(*draws.shape[:-1],6)
    temperature=max(.1,np.median(distances[tr].min(-1)))
    hist=softmax(-distances/temperature,axis=-1).mean(2)
    for i,j in paths(np.arange(3)):
        src=x[:,i]; dst=x[:,j]
        base=fit(src[tr],dst[tr])(src)
        h=hist[:,i]
        excess=h-fit(src[tr],h[tr])(src)
        err=dst[tr]-base[tr]
        correction=fit(excess[tr],err,1.)
        v=variances[:,i]
        v=v-fit(src[tr],v[tr])(src)
        def inject(feature):
            return fit(feature[tr],err,1.)(feature[test])
        held=base[test]
        actual=dst[test]
        candidates=dict(mean=held, plus_comp=held+inject(h), residual_comp=held+correction(excess[test]),
                        swapped_comp=held+correction(np.roll(excess[test],1,axis=0)), plus_var=held+inject(v),
                        stage=np.broadcast_to(dst[tr].mean(0),actual.shape))
        pre=f"comp{i}{j}"
        record(pre,candidates,actual,g[test])
        pairs=near(src[test])
        a,b=pairs.T
        diff={k:pred[a]-pred[b] for k,pred in candidates.items()}
        diff["zero"]=np.zeros_like(actual[a])
        record(pre+"pair",diff,actual[a]-actual[b],np.array([f"{u}|{v}" for u,v in zip(g[test][a],g[test][b])]))
        arrays[pre+"_near"]=pairs
        arrays[pre+"_source_distance"]=np.sqrt(np.mean((src[test][a]-src[test][b])**2,axis=-1))
        arrays[pre+"_future_distance"]=np.sqrt(np.mean((actual[a]-actual[b])**2,axis=-1))
        arrays[pre+"_all_distances"]=np.array([(np.mean((src[test][u]-src[test][v])**2)**.5,
                         np.mean((actual[u]-actual[v])**2)**.5) for u in range(len(held)) for v in range(u)])


def fly():
    with np.load(ROOT/"fly.npz") as f:d=dict(f)
    groups=["exp3","exp10"]
    ages=d["ages"]
    def cells(lib,i):
        return d["x"][(d["lib"]==lib)&(d["age"]==ages[i])]
    fits=[cells("exp1",i) for i in range(3)]
    rng=np.random.default_rng(19)
    reference=np.stack([a[rng.choice(len(a),min(map(len,fits)),replace=False)] for a in fits])
    hist,decoder=project_fit(reference,19)
    # The same fitted map and transition operator are retained for every held measurement arm.
    T=operator([np.stack([hist(a) for a in fits])])
    atac=d["a"]
    def profiles(a):
        matched=align(a,reference,d["degree"],"graph",19)
        return np.stack([hist(z) for z in matched])
    correct=profiles(atac)
    null=np.stack([profiles(atac[:,:,permute(d["degree"],2000+k)]) for k in range(64)])
    pp=[(1,2),(2,3),(1,3)]
    truth=np.stack([[cells(g,j).mean(0) for i,j in pp] for g in groups])
    results={}
    for g in groups:
        for i,j in pp:
            raw=cells(g,i)
            mean=raw.mean(0)
            h=hist(raw)
            choices=dict(mean_only=hist(mean[None]),composition=h,atac=.75*h+.25*correct[i],
                         wrong_window=.75*h+.25*correct[i-1])
            for k,v in enumerate(null):
                choices[f"random{k:02}"]=.75*h+.25*v[i]
            for k,init in choices.items():
                # Only the original independent ATAC window is measured. No future assay in the rollout.
                prediction=mean+(init@np.linalg.matrix_power(T,j-i)-init)@decoder
                results.setdefault(k,[]).append(prediction)
    pred={k:np.stack(v).reshape(truth.shape) for k,v in results.items()}
    record("fly",pred,truth,groups)
    record("fly_pair",{k:(v[0]-v[1])[None] for k,v in pred.items()},(truth[0]-truth[1])[None],["exp3|exp10"])
    arrays["fly_pairs"]=pp
    arrays["fly_origin_distance"]=[np.mean((cells(groups[0],i).mean(0)-cells(groups[1],i).mean(0))**2)**.5 for i,j in pp]


if __name__=="__main__":
    phase_tests()
    composition()
    fly()
    (ROOT/"increments.json").write_text(json.dumps(scores,indent=2))
    np.savez_compressed(ROOT/"increments-pred.npz",**arrays)
    print("increments finished",list(scores),flush=True)
