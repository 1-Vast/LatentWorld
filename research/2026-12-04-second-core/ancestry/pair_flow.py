"""Forecast exchangeable pairs across two sampled population transitions."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import h5py
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist


def biddy():
    source="/root/autodl-tmp/lcw_core_transport.bwEjGOBH/biddy/data.h5ad"
    with h5py.File(source) as h:
        o=h["obs"]
        def field(k): return o["__categories/"+k][:].astype(str)[o[k][:]]
        stages=field("time_info")
        labels=field("state_info")
        cc=h["obsm/X_clone_D0"]
        cl=csr_matrix((cc["data"][:],cc["indices"][:],cc["indptr"][:]),shape=cc.attrs["shape"])
        assert (np.asarray((cl!=0).sum(1)).ravel()<=1).all()
        xg=h["X"]
        x=csr_matrix((xg["data"][:],xg["indices"][:],xg["indptr"][:]),shape=xg.attrs["shape"]).astype(float)
        x.data=np.log1p(x.data)
    for name,times in (("Biddy-early",[9,15,21]),("Biddy-late",[12,21,28])):
        counts=[];rna=None
        for j,t in enumerate(times):
            mask=stages==f"Day{t}"
            co=cl[mask].T
            counts.append(co@(labels[mask,None]==np.unique(labels)).astype(float))
            if j==0: rna=(co@x[mask]).tocsr()
        cnt=np.stack(counts,axis=1); n=cnt.sum(2)
        use=np.where((n[:,0]>=1)&(n[:,1]>=1)&(n[:,2]>=2))[0]
        features=rna[use].toarray()/n[use,0,None]
        units=use.astype(str)
        np.savez_compressed(name+".npz",n=cnt[use],x=features,unit=units,block=units,
                            time=np.array(times)*24,labels=np.unique(labels))


def unitfold(g):
    units=sorted(set(g),key=lambda u:hashlib.sha256(("pair-flow/"+u).encode()).digest())
    size=min(4,len(units))
    ix=np.array([units.index(u)%size for u in g])
    return [(np.where(ix!=k)[0],np.where(ix==k)[0]) for k in range(size)]


def simplex(x):
    return x/x.sum(-1,keepdims=True)


def pair(n):
    size=n.sum(1)
    U=n[:,:,None]*n[:,None,:]
    k=n.shape[1]
    U[:,np.arange(k),np.arange(k)]-=n
    valid=size>1
    U[valid]/=(size[valid]*(size[valid]-1))[:,None,None]
    p=simplex(n[~valid]+1e-12)
    U[~valid]=p[:,:,None]*p[:,None,:]
    return U


def match(q,p):
    s=np.maximum((q+q.swapaxes(-1,-2))*.5,0)+.0003*p[:,:,None]*p[:,None,:]
    s=s/s.sum((1,2),keepdims=True)
    for k in range(240):
        a=np.sqrt(p/s.sum(2))
        s=s*a[:,:,None]*a[:,None,:]
        if k%10==0 and np.abs(s.sum(2)-p).max()<2e-7: break
    for i in np.flatnonzero(np.max(np.abs(s.sum(2)-p),axis=1)>2e-7):
        for _ in range(80):
            marginal=s[i].sum(1)
            if np.max(np.abs(marginal-p[i]))<2e-8: break
            step=np.linalg.solve(np.diag(marginal)+s[i],p[i]-marginal)
            scale=np.exp(step/max(1.,np.abs(step).max()))
            s[i]*=scale[:,None]*scale[None,:]
    assert np.max(np.abs(s.sum(2)-p))<2e-5
    return s


def fit_step(a,b,ub,nb):
    k=a.shape[1]
    P=.7*np.eye(k)+.3*b.mean(0)
    for _ in range(80):
        cond=a[:,:,None]*P
        assigned=cond/np.maximum(cond.sum(1,keepdims=True),1e-15)
        P=simplex((assigned*b[:,None,:]).sum(0)+1.*b.mean(0)+.04)
    ok=nb.sum(1)>1
    total=ub[ok].mean(0) if ok.any() else np.eye(k)/k
    tables=np.einsum("ic,imn->cmn",a[ok],ub[ok])+2*total+1e-7
    return P,match(tables,P)


def push(pair_state,p,P,A,rho):
    transported=P.T@pair_state@P
    shared=np.einsum("ic,cmn->imn",p,A)
    return (1-rho)*transported+rho*shared


def setup(data,tr,te):
    counts=data["n"].astype(float)
    n=counts[tr];k=n.shape[-1]
    qp=[pair(n[:,s]) for s in range(3)]
    mean=[simplex(v+.02).mean(0) for v in n.transpose(1,0,2)]
    prop=[simplex(n[:,s]+.7*mean[s]) for s in range(3)]
    raw=data["x"]
    keep=np.argsort(-raw[tr].var(0),kind="stable")[:min(128,raw.shape[1])]
    x=raw[:,keep];x=(x-x[tr].mean(0))/np.maximum(x[tr].std(0),.02)
    d=cdist(x[te],x[tr],"sqeuclidean")/max(np.median(cdist(x[tr],x[tr],"sqeuclidean")),1e-9)
    p0=simplex(counts[te,0]+.7*mean[0])
    a0=match(pair(counts[te,0]),p0)
    mats=[fit_step(prop[i],prop[j],qp[j],n[:,j]) for i,j in ((0,1),(1,2),(0,2))]
    weight={}
    for width in (.12,.5,2.):
        weight[width]=simplex(np.exp(-(d-d.min(1,keepdims=True))/width))
    weight[10000]=np.full_like(d,1/len(tr))
    return (p0,a0,mats,prop,qp,weight,counts[te,2],data["block"][te],data["time"])


def margins(state):
    p0,_,mats,ps,qp,weight,*_=state
    for j in (1,2):
        ref=p0@mats[0 if j==1 else 2][0]
        for scale,w in weight.items():
            for alpha in (0.,.5,1.):
                p=(1-alpha)*ref+alpha*(w@ps[j])
                yield str(j)+"/"+str(scale)+"/"+str(alpha),simplex(p+.0001)


def generate(state,p1,p2,need_extra=None):
    p0,q0,mats,ps,qp,w,truth,g,time=state
    P0,A0=mats[0];P1,A1=mats[1];P2,A2=mats[2]
    k=p0.shape[1];n=len(p0);diag=np.eye(k)[None]*p2[:,:,None]
    ind=p2[:,:,None]*p2[:,None,:]
    yield "independent","fixed",ind
    common=qp[2].mean(0)
    yield "end reference","fixed",match(np.broadcast_to(common,(n,k,k)),p2)
    for weight in (.1,.4,.7,.93):
        yield "Dirichlet",str(weight),(1-weight)*ind+weight*diag
    for width,ww in w.items():
        for shrink in (.2,.65,.95):
            tab=(ww@qp[2].reshape(len(qp[2]),-1)).reshape(n,k,k)
            yield "joint direct",f"{width}/{shrink}",match((1-shrink)*common+shrink*tab,p2)
    T=np.diff(time); scale=T/min(T)
    qbar=qp[1].mean(0)
    for r in (0.,.2,.6,.95):
        rr=1-(1-r)**scale
        q1=match(push(q0,p0,P0,A0,rr[0]),p1)
        def finish(q): return match(push(q,p1,P1,A1,rr[1]),p2)
        key=str(r)
        yield "flow",key,finish(q1)
        yield "same-law direct",key,match(push(q0,p0,P2,A2,1-(1-r)**scale.sum()),p2)
        yield "static conditional",key,match((1-r)*ind+r*np.einsum("ic,cmn->imn",p0,A2),p2)
        yield "shared midpoint ref",key,finish(match(np.broadcast_to(qbar,q1.shape),p1))
        if need_extra==key:
            yield "reset independent",key,finish(p1[:,:,None]*p1[:,None,:])
            yield "clear initial interaction",key,finish(match(push(p0[:,:,None]*p0[:,None,:],p0,P0,A0,rr[0]),p1))
            count=np.zeros(n);swapped=np.zeros(n)
            for i in range(n):
                peers=np.flatnonzero((np.arange(n)!=i)&(g==g[i]))
                if not len(peers) and len(set(g))==n:
                    peers=np.flatnonzero(np.arange(n)!=i)
                if not len(peers): continue
                if len(peers)>24:
                    peers=np.random.default_rng(801+i).choice(peers,24,replace=False)
                pi=np.repeat(p1[i:i+1],len(peers),0);end=np.repeat(p2[i:i+1],len(peers),0)
                old=match(q1[peers],pi)
                zz=match(push(old,pi,P1,A1,rr[1]),end)
                swapped[i]=(-pair(truth[i:i+1])*np.log(np.maximum(zz,1e-12))).sum((1,2)).mean()
                count[i]=len(peers)
            yield "swap NLL",key,np.stack([swapped,count],1)


def add(tree,key,v,g):
    tree.setdefault(key,[]).extend(v[g==u].mean() for u in set(g))


def run(name):
    ds=np.load(name+".npz")
    block=ds["block"];n=ds["n"];out={};by={};us=[];cfg=[]
    for i,(tr,te) in enumerate(unitfold(block)):
        inner_groups=block[tr] if len(set(block[tr]))>1 else ds["unit"][tr]
        inner=[(tr[a],tr[b]) for a,b in unitfold(inner_groups)]
        fs=[setup(ds,u,v) for u,v in inner]
        ranks={}
        for f,(_,v) in zip(fs,inner):
            for key,p in margins(f):
                j=int(key[0]);e=-(simplex(n[v,j])*np.log(p)).sum(1)
                add(ranks,key,e,block[v])
        mk=[min([k for k in ranks if k.startswith(str(j)+"/")],key=lambda k:np.mean(ranks[k])) for j in (1,2)]
        grid={}
        for f,(_,v) in zip(fs,inner):
            m=dict(margins(f));truth=pair(n[v,2])
            for fam,key,z in generate(f,m[mk[0]],m[mk[1]]):
                add(grid,(fam,key),-(truth*np.log(np.maximum(z,1e-12))).sum((1,2)),block[v])
        best={fam:min([k for f,k in grid if f==fam],key=lambda k:np.mean(grid[fam,k])) for fam,_ in grid}
        state=setup(ds,tr,te);m=dict(margins(state));truth=pair(n[te,2])
        cfg.append([mk,best]);us.extend(block[te])
        out[f"{i}/truth"]=truth;out[f"{i}/unit"]=ds["unit"][te];out[f"{i}/block"]=block[te]
        for fam,key,z in generate(state,m[mk[0]],m[mk[1]],best["flow"]):
            if key!=best.get(fam,best["flow"]):continue
            if fam=="swap NLL":
                e=np.where(z[:,1]>0,z[:,0],np.nan)
            else:
                e=-(truth*np.log(np.maximum(z,1e-12))).sum((1,2))
            by.setdefault(fam,[]).extend(e);out[f"{i}/{fam}"]=z
    blocks=np.array(us);unique=np.unique(blocks)
    vals={k:np.array([np.nanmean(np.asarray(v)[blocks==g]) if np.any(np.isfinite(np.asarray(v)[blocks==g])) else np.nan for g in unique]) for k,v in by.items()}
    draws=np.random.default_rng(894).integers(len(unique),size=(10000,len(unique)))
    result=dict(name=name,cases=len(us),blocks=len(unique),time=ds["time"].tolist(),labels=ds["labels"].tolist(),NLL={k:float(np.nanmean(v)) if np.isfinite(v).any() else None for k,v in vals.items()},
                flow_difference={k:np.nanquantile(np.nanmean((vals["flow"]-v)[draws],axis=1),[.025,.975]).tolist() if np.isfinite(v).any() else None for k,v in vals.items()},configs=cfg)
    np.savez_compressed(name+"-predictions.npz",**out)
    Path(name+"-result.json").write_text(json.dumps(result,indent=2))
    print(name,result["NLL"],flush=True)


if __name__=="__main__":
    for name in sys.argv[1:]:
        if name=="prepare": biddy()
        else: run(name)
