"""Score whole future paths, one held-out culture or clone per unit."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist


def groupscore(v,groups):
    return np.mean([np.mean(v[groups==g]) for g in np.unique(groups)])


def designs(x,tr,va):
    x=(x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-3)
    a=x[tr];b=x[va]
    da=cdist(a,a,"sqeuclidean");dv=cdist(b,a,"sqeuclidean")
    bw=max(np.median(da),1e-10)
    raw={"rbf":(np.exp(-da/bw),np.exp(-dv/bw)), "linear":(a@a.T/a.shape[1],b@a.T/a.shape[1])}
    out={}
    for label,(k,v) in raw.items():
        vc=v-k.mean(0)-v.mean(1,keepdims=True)+k.mean()
        kc=k-k.mean(0)-k.mean(1,keepdims=True)+k.mean()
        eig,u=np.linalg.eigh(kc)
        for lam in (.1,1,10):
            out[f"{label}{lam}"]=((vc@u)/(np.maximum(eig,0)+lam))@u.T+1/len(a)
    for w in (.2,1,10):
        k=np.exp(-(dv-dv.min(1,keepdims=True))/(w*bw));out[f"knn{w}"]=k/k.sum(1,keepdims=True)
    out["common"]=np.full_like(dv,1/len(a))
    return out


def setup(bag,tr,va):
    strength=bag[tr].mean((0,1))
    gene=np.argsort(-strength,kind="stable")[:128]
    v=bag[:,:,gene]
    cut=np.median(v[tr],axis=0)
    b=v>cut
    times=v.shape[1]-1
    codes=np.array(list(itertools.product((0,1),repeat=times)))
    hist=b[tr,1:].transpose(0,2,1)
    yindex=(b[va,1:].transpose(0,2,1)*2**np.arange(times)[::-1]).sum(2)
    onehot=(hist[:,:,None,:]==codes[None,None,:,:]).all(-1).astype(float)
    d=designs(v[:,0],tr,va)
    return v,b,tr,va,gene,codes,hist,yindex,onehot,d


def set_margins(z,p,target_codes):
    # Multivariate iterative proportional fitting on a strictly positive table.
    for _ in range(1800):
        for j in range(p.shape[-1]):
            high=target_codes[:,j]==1
            m=z[:,:,high].sum(2)
            low=z[:,:,~high].sum(2)
            z[:,:,high]*=(p[:,:,j]/np.maximum(m,1e-30))[:,:,None]
            z[:,:,~high]*=((1-p[:,:,j])/np.maximum(low,1e-30))[:,:,None]
        if abs(z@target_codes-p).max()<1e-7:
            break
    assert abs(z@target_codes-p).max()<1e-5
    return z


def margins(f):
    v,b,tr,va,gene,codes,hist,idx,onehot,d=f
    truth=b[tr,1:].transpose(0,2,1).astype(float)
    level=(truth.sum(0)+.5)/(len(tr)+1)
    result={}
    for k,w in d.items():
        raw=(w@truth.reshape(len(tr),-1)).reshape(len(va),*level.shape)
        for s in (.05,.3):
            result[k+f"-{s}"]=(1-s)*np.clip(raw,0,1)+s*level
    # Same-gene origin information is a competitive high-dimensional control.
    src=b[tr,0]; test=b[va,0]
    for count in (2,8,32):
        cond=[]
        for i in (0,1):
            sel=(src==i)
            cond.append(((truth*sel[:,:,None]).sum(0)+count*level)/(sel.sum(0)[:,None]+count))
        result[f"pergene{count}"]=np.where(test[:,:,None],cond[1],cond[0])
    return result


def channel(p,f,r):
    odds=((1-r)/r)**2
    a=(1-f)*(odds-1)
    b=1+(f-p)*(odds-1)
    lo=2*p/(b+np.sqrt(b*b+4*a*p))
    hi=odds*lo/(1+(odds-1)*lo)
    return lo,hi


def mixture(w,history,p,codes,r,lifetime,duration,static=False):
    n,g,m=p.shape
    h=history.copy()
    if static:
        h=np.repeat(h[:,:,:1],m,axis=2)
    frac=(w@h.reshape(len(h),-1)).reshape(n,g,m)
    lo,hi=channel(p,frac,r)
    out=np.zeros((n,g,len(codes)))
    stay=np.exp(-np.asarray(duration)/lifetime) if np.isfinite(lifetime) else np.ones(m-1)
    for i in range(n):
        z=np.where(h,hi[i,None],lo[i,None])
        for k,code in enumerate(codes):
            em=np.where(code[None,None,:],z,1-z)
            weights=w[i,:,None]*em[:,:,0]
            for j in range(1,m):
                weights=(stay[j-1]*weights+(1-stay[j-1])*w[i,:,None]*weights.sum(0))*em[:,:,j]
            out[i,:,k]=weights.sum(0)
    assert abs(out@codes-p).max()<1e-8
    return out


def markov(q,codes):
    if codes.shape[1]!=3:
        return q.copy()
    tab=q.reshape(*q.shape[:2],2,2,2)
    a=tab.sum(4,keepdims=True);b=tab.sum(2,keepdims=True)
    return (a*b/np.maximum(a.sum(2,keepdims=True),1e-14)).reshape(q.shape)


def models(f,p,duration):
    v,b,tr,va,gene,codes,h,idx,y,d=f
    ind=np.prod(np.where(codes[None,None,:,:],p[:,:,None,:],1-p[:,:,None,:]),axis=-1)
    yield "independent","fixed",ind
    center=(y.sum(0)+.5)/(len(tr)+y.shape[2]*.5)
    for name,w in d.items():
        raw=(w@y.reshape(len(tr),-1)).reshape(len(va),*center.shape)
        raw=raw.clip(1e-5,None)
        raw/=raw.sum(2,keepdims=True)
        for sm in (.1,.5):
            z=(1-sm)*raw+sm*center[None]
            yield "direct joint",name+str(sm),z
            yield "matched direct joint",name+str(sm),set_margins(z.copy(),p,codes)
    for name in ("common","knn0.2","knn1"):
        w=d[name]
        for r in (.08,.20,.35):
            for life in (np.inf, max(duration)*2):
                key=f"{name}/{r}/{life}"
                q=mixture(w,h,p,codes,r,life,duration)
                yield "persistent",key,q
                yield "Markov",key,markov(q,codes)
            yield "static shared",f"{name}/{r}",mixture(w,h,p,codes,r,np.inf,duration,True)
    # Pair randomized across training clones. Keeps each stage prevalence.
    shuffled=h.copy()
    for j in range(1,h.shape[2]):
        shuffled[:,:,j]=np.roll(shuffled[:,:,j],(7*j)%len(h),axis=0)
    yield "shuffled training", "fixed",mixture(d["common"],shuffled,p,codes,.20,np.inf,duration)


def loss(q,idx):
    return -np.take_along_axis(np.log(np.clip(q,1e-14,1)),idx[:,:,None],axis=2)[:,:,0].mean(1)


def assess(name):
    ds=np.load(name+".npz")
    bag,gr,ids=ds["bag"],ds["groups"],ds["ids"]
    duration=np.diff(ds["time"][1:])
    if "role" in ds:
        role=ds["role"]
        tu=np.where(role=="train")[0]
        tv=np.where(role=="val")[0]
        te=np.where(role=="test")[0]
        folds=[(tu,te,[(tu,tv)])]
    else:
        fold=ds["fold"]; folds=[]
        for k in np.unique(fold):
            tu=np.where(fold!=k)[0]; te=np.where(fold==k)[0]
            inner=[(tu[fold[tu]!=j],tu[fold[tu]==j]) for j in np.unique(fold[tu])]
            folds.append((tu,te,inner))
    records={}; config=[]; arrays={}; allgroup=[]; allids=[]
    for fi,(tu,te,inner) in enumerate(folds):
        fcv=[setup(bag,u,v) for u,v in inner]
        grid=[margins(f) for f in fcv]
        ranks={}
        for k in grid[0]:
            vals=[];gs=[]
            for f,mu in zip(fcv,grid):
                p=mu[k];w=f[1][f[3],1:].transpose(0,2,1)
                vals.extend(-np.log(np.where(w,p,1-p)).mean((1,2))); gs.extend(gr[f[3]])
            ranks[k]=groupscore(np.array(vals),np.array(gs))
        chosen_m=min(ranks,key=ranks.get)
        table={}
        for f,mm in zip(fcv,grid):
            for fam,key,q in models(f,mm[chosen_m],duration):
                slot=table.setdefault((fam,key),[[],[]])
                slot[0].extend(loss(q,f[7]));slot[1].extend(gr[f[3]])
        scores={k:groupscore(np.array(v),np.array(g)) for k,(v,g) in table.items()}
        chosen={f:min((k for f1,k in scores if f1==f),key=lambda k:scores[f,k]) for f,_ in scores}
        end=setup(bag,tu,te);p=margins(end)[chosen_m]
        best={f:q for f,k,q in models(end,p,duration) if k==chosen[f]}
        best["own adjacent Markov"]=markov(best["persistent"],end[5])
        # Swap only dependence. The person's own future margins remain exactly fixed.
        sw=[]
        for i in range(len(te)):
            legal=np.flatnonzero((gr[te]==gr[te][i])&(np.arange(len(te))!=i))
            if not len(legal):
                legal=np.flatnonzero(np.arange(len(te))!=i)
            if len(legal):
                tables=best["persistent"][legal].copy()
                sw.append(set_margins(tables,np.broadcast_to(p[i],tables.shape[:2]+(p.shape[-1],)),end[5]).mean(0))
            else:
                sw.append(best["persistent"][i])
        best["swapped dependence"]=np.stack(sw)
        for fam,q in best.items():
            records.setdefault(fam,[]).extend(loss(q,end[7]))
            arrays[f"{fi}/{fam}"]=q
        arrays[f"{fi}/truth"]=end[7];arrays[f"{fi}/ids"]=ids[te]; arrays[f"{fi}/genes"]=ds["genes"][end[4]]
        allgroup.extend(gr[te]);allids.extend(ids[te])
        config.append({"marginal":chosen_m,"joints":chosen})
    groups=np.asarray(allgroup);ug=np.unique(groups)
    bv={f:np.array([np.mean(np.asarray(v)[groups==u]) for u in ug]) for f,v in records.items()}
    boot=np.random.default_rng(3148).integers(len(ug),size=(10000,len(ug)))
    result={"study":name,"train_test_rows":[[len(a),len(b)] for a,b,_ in folds],"n_test":len(allids),"n_groups":len(ug),
            "groups":ug.tolist(),"scores":{f:float(v.mean()) for f,v in bv.items()},"group_scores":{f:v.tolist() for f,v in bv.items()},
            "paired_ci":{f:np.quantile((bv["persistent"]-v)[boot].mean(1),[.025,.975]).tolist() for f,v in bv.items()},
            "configs":config}
    np.savez_compressed(name+"-predictions.npz",**arrays)
    Path(name+"-score.json").write_text(json.dumps(result,indent=2))
    print(name,len(ug),result["scores"],flush=True)


if __name__=="__main__":
    for name in sys.argv[1:]:
        assess(name)
