"""Frozen second-order fit tested on three distinct recovered descendants."""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import forecast as fc


def templates(y, beta, mix):
    f = y.sum(2)
    mu = f.mean(0)+1e-5/f.shape[1]
    mu /= mu.sum()
    f = (1-beta)*f+beta*mu
    w = np.r_[np.full(len(f),(1-mix)/len(f)),mix+.00001]
    return np.vstack([f,mu]),w


def moment(f,w):
    n,k = f.shape
    return ((f.T*w)@(f[:,:,None]*f[:,None,:]).reshape(n,-1)).reshape(k,k,k)


def scaled(p,f,w):
    K = (f.T*w)@f
    s = np.ones_like(p)
    for _ in range(150):
        s *= np.sqrt(p/np.maximum(s*(s@K),1e-25))
    out = []
    for a in s:
        v = f*a
        mass = v.sum(1)
        out.append(moment(v/mass[:,None],w*mass**2))
    return np.stack(out)


def kl_mix(p,f,w,atom):
    mu = w@f/w.sum()
    atoms = np.eye(len(mu))
    f = np.vstack([f,atoms])
    weights = np.r_[(1-atom)*w/w.sum(),atom*mu]
    out=[]
    for m in p:
        def fun(x):
            z = f@x + np.log(weights)
            norm = logsumexp(z)
            return norm-m@x,np.exp(z-norm)@f-m
        fit=minimize(fun,np.zeros(len(mu)),jac=True,method="L-BFGS-B",options={"maxiter":250,"ftol":1e-13,"gtol":1e-9})
        z=f@fit.x+np.log(weights)
        v=np.exp(z-logsumexp(z))
        out.append(moment(f,v))
    return np.stack(out)


def dm(p,rho):
    if rho <= 0:
        return p[:,None,None]*p[None,:,None]*p[None,None,:]
    a=(1-rho)/rho
    eye=np.eye(len(p))
    return p[:,None,None]*(a*p[None,:,None]+eye[:,:,None])/(a+1)*(a*p[None,None,:]+eye[:,None,:]+eye[None,:,:])/(a+2)


def maxent(q):
    k=len(q)
    f=np.full((k,k,k),1/k**3)
    for it in range(1000):
        f *= q[:,:,None]/np.maximum(f.sum(2,keepdims=True),1e-35)
        f *= q[:,None,:]/np.maximum(f.sum(1,keepdims=True),1e-35)
        f *= q[None,:,:]/np.maximum(f.sum(0,keepdims=True),1e-35)
        if it%10==0 and max(np.max(abs(f.sum(a)-q)) for a in (0,1,2)) < 1e-8:
            break
    return np.mean([f.transpose(o) for o in itertools.permutations(range(3))],axis=0)


def distinct(a):
    k = len(a)
    ia,ib,ic = np.indices((k,k,k))
    f=a[ia]*(a[ib]-(ia==ib))*(a[ic]-(ia==ic)-(ib==ic))
    return f/f.sum()


def overlap(a,b):
    pairs=(a[:,None]*a[None,:]-np.diag(a))
    t=pairs[:,:,None]*b[None,None,:]
    return (t+t.transpose(1,2,0)+t.transpose(2,0,1))/(3*t.sum())


def triples(name,groups):
    d=np.load(fc.ROOT/(name+".npz"))
    idx={g:i for i,g in enumerate(d["group"])}
    out=[]
    k=len(d["classes"])
    for group in groups:
        i=idx[group]
        if "rep" in d:
            a,b = d["rep"][i]
            both=[overlap(a,b) for a,b in ((a,b),(b,a)) if a.sum()>=2 and b.sum()>=1]
            t=np.mean(both,axis=0) if both else np.zeros((k,k,k))
        else:
            a=np.rint(d["y"][i]*d["future_n"][i])
            t=distinct(a) if a.sum()>=3 else np.zeros((k,k,k))
        out.append(t)
    return np.stack(out)


def evaluate(name):
    x,y,split,ids,classes=fc.load(name)
    y3=triples(name,ids)
    tr=np.where(split!="test")[0]
    tri=np.where((split!="test") & (y3.sum((1,2,3))>.9))[0]
    te=np.where((split=="test") & (y3.sum((1,2,3))>.9))[0]
    conf=json.loads(Path("scores.json").read_text())[name]["config"]
    p_file=np.load(name+"-pred.npz")
    where={g:i for i,g in enumerate(p_file["group"])}
    ip=[where[ids[i]] for i in te]
    p=p_file["p"][ip]
    t=y3[te]
    k=len(classes)
    items=np.array(list(itertools.combinations_with_replacement(range(k),3))).T
    mult=np.array([len(set(itertools.permutations(x))) for x in items.T])
    c=y3[(slice(None),) + tuple(items)]*mult[None,:]
    fr=np.array([int(fc.hashlib.sha256(("clone-v1-"+str(g)).encode()).hexdigest()[:12],16)%4 for g in ids])
    folds=[(tri[fr[tri]!=f],tri[fr[tri]==f]) for f in range(4)]
    dm_name,_,d,dcommon,_=fc.fitted(x,c,tri,te,folds)
    f,w=templates(y[tr],*conf["balanced fate cloud"])
    cloud=scaled(p,f,w)
    g2=p_file["balanced fate cloud"][ip]
    qerr=float(abs(cloud.sum(3)-g2).max())
    assert qerr<1e-6
    ent=np.stack([maxent(q) for q in g2])
    eerr=float(max(abs(ent.sum(a)-g2).max() for a in (1,2,3)))
    pred={"independent":np.stack([dm(pi,0) for pi in p]),
          "frozen DM":np.stack([dm(pi,conf["rho"]) for pi in p]),
          "balanced fate cloud":cloud,"pairwise max entropy":ent}
    # Training-only three-body tuning of the competing Dirichlet concentration.
    marg_name,ptr,_,_,_=fc.fitted(x,y.sum(2),tr,te,[(tr[fr[tr]!=f],tr[fr[tr]==f]) for f in range(4)])
    assert marg_name==conf["marginal"]
    pos={j:i for i,j in enumerate(tr)}
    mtri=ptr[[pos[j] for j in tri]]
    def tune_dm(r):
        return np.mean([fc.loss(yi[None,:,:,:], dm(mi,r)[None,:,:,:])[0] for yi,mi in zip(y3[tri],mtri)])
    rho=min(np.linspace(0,.98,50),key=tune_dm)
    pred["triples-tuned DM"]=np.stack([dm(pi,rho) for pi in p])
    # Use inner-OOF early p when choosing the template hull's pure state weight.
    def inner_kl(atom):
        total=0
        for j in range(4):
            va=tri[fr[tri]==j]; tt=tr[fr[tr]!=j]
            hf,hw=templates(y[tt],*conf["balanced fate cloud"])
            q=kl_mix(ptr[[pos[i] for i in va]],hf,hw,atom)
            total+=fc.loss(y3[va],q).sum()
        return total
    atom=min((.02,.15,.5),key=inner_kl)
    pred["KL-weighted fate templates"]=kl_mix(p,f,w,atom)
    # All local template variants share input normalization and kernel bandwidths
    # with direct joint fits. Select instead among just RNA-weighted templates.
    vv={b:0. for b in (.125,.5,2)}
    for a,b in folds:
        cp=fc.candidates(x,c,a,b)
        for bw in vv:
            vv[bw]+=fc.loss(c[b],cp[f"neighbor{bw}"]).sum()
    near_name="neighbor"+str(min(vv,key=vv.get))
    near=fc.candidates(x,c,tri,te)[near_name]
    vals={key:fc.loss(t,v) for key,v in pred.items()}
    extract=c[te]
    for key,v in [("RNA direct joint",d),("nearest empirical triples",near),("common",dcommon)]:
        vals[key]=fc.loss(extract,v/mult[None,:])
    vals["swapped origin"]=np.mean([fc.loss(t,np.roll(cloud,j,axis=0)) for j in range(1,len(te))],axis=0)
    boot=np.random.default_rng(719).integers(len(te),size=(10000,len(te)))
    contrasts={}
    for key,val in vals.items():
        extra=vals["balanced fate cloud"]-val
        contrasts[key]=[float(extra.mean()),*np.quantile(extra[boot].mean(1),[.025,.975]).tolist()]
    np.savez_compressed(name+"-triple.npz",group=ids[te],y=t,p=p,classes=classes,**pred,
                        compressed_direct=d,compressed_neighbor=near,compressed_common=dcommon)
    return {"n_test":len(te),"n_train_triples":len(tri),"n_train_pairs":len(tr),"max_marginal_error":qerr,
            "maxent_moment_error":eerr,"direct":dm_name,"local_template":near_name,"kl_atom":atom,
            "rho_three":float(rho),"NLL":{k:float(v.mean()) for k,v in vals.items()},"cloud_minus":contrasts}


if __name__=="__main__":
    out={}
    for name in ("M-csf","G-csf","CellTag"):
        out[name]=evaluate(name)
        print(name,out[name]["n_test"],out[name]["NLL"],flush=True)
        Path("triple-scores.json").write_text(json.dumps(out,indent=2))
