"""Can a frozen pair generator forecast homogeneity among four recovered descendants?"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

import forecast as fc


BIO = Path("/root/autodl-tmp/lcw_clone_concordance.H7I4lZ9r")
BIDDY = Path("/root/autodl-tmp/lcw_core_transport.bwEjGOBH/biddy")


def factorial_fraction(counts,n):
    a=np.array(counts,float)
    ways=np.prod(np.maximum(a[:,None]-np.arange(n),0),axis=1)
    return ways/np.prod(a.sum()-np.arange(n))


def four(name,ids,data):
    mapping={str(g):j for j,g in enumerate(data["group"])}
    target = []
    for g in ids:
        j=mapping[str(g)]
        if "rep" in data:
            a,b=data["rep"][j]
            if min(a.sum(),b.sum())<2:
                target.append(np.nan)
            else:
                target.append(factorial_fraction(a,2)@factorial_fraction(b,2))
        else:
            a=np.rint(data["y"][j]*data["future_n"][j])
            target.append(factorial_fraction(a,4).sum() if a.sum()>=4 else np.nan)
    return np.array(target)


def parts(pair,p,random_intercept):
    g=pair.sum(2)
    mu=g.mean(0)+1e-5/g.shape[1]
    mu/=mu.sum()
    f=np.vstack((.75*g+.25*mu,mu))
    w=np.r_[np.full(len(g),.8/len(g)),.20001]
    w/=w.sum()
    p=np.maximum(p,1e-14);p/=p.sum()
    if random_intercept:
        logf=np.log(f)
        def obj(v):
            z=logf+v
            norm=logsumexp(z,axis=1)
            r=np.exp(z-norm[:,None])
            return w@norm-p@v,w@r-p
        fit=minimize(obj,np.zeros_like(p),jac=True,method="L-BFGS-B",options={"ftol":1e-14,"gtol":1e-10,"maxiter":300})
        z=logf+fit.x
        counts=np.exp(z-logsumexp(z,axis=1)[:,None])
        return w,counts
    base=(f.T*w)@f
    s=np.ones_like(p)
    for it in range(200):
        s*=np.sqrt(p/np.maximum(s*(base@s),1e-30))
    v=f*s
    mass=v.sum(1)
    return w*mass**2,v/mass[:,None]


def dprob(p,r):
    if r==0:
        return (p**4).sum(1)
    alpha=(1-r)/r
    return np.prod([(alpha*p+i)/(alpha+i) for i in range(4)],axis=0).sum(1)


def one(name,path,training_path):
    if name.startswith("Biddy"):
        fc.ROOT=training_path
    data=np.load(fc.ROOT/(name+".npz"))
    x,y,split,ids,classes=fc.load(name)
    target=four(name,ids,data)
    tr=np.where(split!="test")[0]
    te=np.where((split=="test")&np.isfinite(target))[0]
    eligible=tr[np.isfinite(target[tr])]
    if len(te)==0:
        return [],{},{}
    f=np.array([int(hashlib.sha256(("clone-v1-"+str(g)).encode()).hexdigest()[:12],16)%4 for g in ids])
    folds=[(tr[f[tr]!=i],tr[f[tr]==i]) for i in range(4)]
    config=json.loads((path/"scores.json").read_text())[name]["config"]
    archive=np.load(path/(name+"-pred.npz"))
    order={g:i for i,g in enumerate(archive["group"])}
    p=archive["p"][[order[g] for g in ids[te]]]
    _,oof,_,_,_=fc.fitted(x,y.sum(2),tr,te,folds)
    pos={j:i for i,j in enumerate(tr)}
    pt=oof[[pos[j] for j in eligible]]
    rho=min(np.linspace(0,.98,50),key=lambda r:np.mean((dprob(pt,r)-target[eligible])**2))
    predict={"independent":dprob(p,0),"frozen DM":dprob(p,config["rho"]),"four tuned DM":dprob(p,rho),
             "common":np.full(len(te),target[eligible].mean())}
    for label,alt in [("marginal balanced generator",False),("random intercept",True)]:
        probabilities=[]
        for pi in p:
            w,theta=parts(y[tr],pi,alt)
            assert abs(w.sum()-1)<1e-5 and max(abs(w@theta-pi))<2e-4
            probabilities.append(w@(theta**4).sum(1))
        predict[label]=np.array(probabilities)
    direct=np.stack([target,1-target],axis=1)
    folds4=[(eligible[f[eligible]!=i],eligible[f[eligible]==i]) for i in np.unique(f[eligible])]
    f4,_,dp,_,_=fc.fitted(x,direct,eligible,te,folds4)
    predict["four direct"]=dp[:,0]
    ipf=archive["balanced empirical pairs"][[order[g] for g in ids[te]]]
    roots=np.sqrt(np.maximum(p,1e-14))
    standardized=ipf/(roots[:,:,None]*roots[:,None,:])-roots[:,:,None]*roots[:,None,:]
    eig=np.linalg.eigvalsh(standardized)[:,0]
    max_n=np.where(eig< -1e-8,1-1/np.minimum(eig,-1e-8),np.inf)
    return ids[te].tolist(),{"truth":target[te],"pair_extension_ceiling":max_n,**predict},{"direct":f4,"rho":float(rho)}


def run(name):
    files=[]
    if name.startswith("Biddy"):
        day=name.lower().replace("biddy-","")
        base=BIDDY/(day+"-testing")
        for fold in range(5):
            # Each fold file has a local training-only marker panel.
            key=f"{name}-fold{fold}"
            files.append((key,base,base))
    else:
        files.append((name,BIO,fc.ROOT))
    groups=[]; vals={}; configs=[]
    for f,path,tr in files:
        ids,arrays,config=one(f,path,tr)
        groups.extend(ids);configs.append(config)
        for k,v in arrays.items():
            vals.setdefault(k,[]).append(v)
    values={k:np.concatenate(v) for k,v in vals.items()}
    y=values["truth"];bounds=values["pair_extension_ceiling"]
    assert len(set(groups))==len(groups)
    losses={k:(a-y)**2+y*(1-y) for k,a in values.items() if k not in ("truth","pair_extension_ceiling")}
    boot=np.random.default_rng(10291).integers(len(y),size=(10000,len(y)))
    main=losses["marginal balanced generator"]
    stats={k:{"mean":s.mean(),"ci_vs":np.quantile((main-s)[boot].mean(1),[.025,.975]).tolist()} for k,s in losses.items()}
    results={"n":len(y),"mean_true":y.mean(),"Brier":stats,"no_16_exchangeable":int((bounds<16).sum()),"models":configs}
    np.savez_compressed(name+"-four.npz",IDs=groups,**values)
    Path(name+"-four.json").write_text(json.dumps(results,indent=2))
    print(name,len(y),{k:round(s.mean(),5) for k,s in losses.items()},flush=True)


if __name__=="__main__":
    for name in sys.argv[1:]:
        run(name)
