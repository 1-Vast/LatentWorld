"""Independent marginalized multinomial random-intercept baseline, same frozen margins."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

SOURCE = Path("/root/autodl-tmp/lcw_clone_concordance.H7I4lZ9r")
sys.path.insert(0, str(SOURCE))
import forecast as fc
import triples as tri


def offsets(y, origin, config):
    beta, power, residual = config
    target = y.sum(2)
    avg = target.mean(0)
    f = (1-beta)*target + beta*(avg + 1.e-5)/(1 + 1.e-5*len(avg))
    z = np.log(f)
    if residual:
        z -= np.log(np.maximum(origin, 1.e-12))
    z = power*(z-z.mean(1, keepdims=True))
    # Identical empirical random effects can be integrated jointly.
    loc, counts = np.unique(np.round(z,12),axis=0,return_counts=True)
    return loc, counts/counts.sum()


def fit_intercept(p,z,w):
    init=np.log(np.maximum(p,1e-14))
    a=(init-init[-1])[:-1]
    def stats(a):
        u = z+np.r_[a,0.][None,:]
        lz=logsumexp(u,axis=1)
        r=np.exp(u-lz[:,None])
        mu=w@r
        return float(w@lz-p[:-1]@a),r,mu
    for it in range(60):
        value,r,mu=stats(a)
        grad=(mu-p)[:-1]
        if np.max(abs(mu-p)) < 1e-10:
            break
        m=r[:,:-1]
        hess=np.diag(mu[:-1])-(m.T*w)@m
        step=np.linalg.solve(hess+1e-11*np.eye(len(a)),grad)
        step=step/max(1.,np.max(abs(step))/6.)
        rate=1.
        while rate>1.e-5 and stats(a-rate*step)[0] > value+1e-12:
            rate*=.5
        a-=rate*step
    _,r,mu=stats(a)
    assert np.max(abs(mu-p)) < 3.e-7,(np.max(abs(mu-p)),p)
    return r


def predictions(d, w, p, order):
    out=[]
    for pi in p:
        q=fit_intercept(pi,d,w)
        if order==2:
            out.append((q.T*w)@q)
        else:
            out.append(tri.moment(q,w))
    return np.stack(out)


def compare(y, old, new):
    own,ref=fc.loss(y,old),fc.loss(y,new)
    rng=np.random.default_rng(5829)
    draws=rng.integers(len(y),size=(10000,len(y)))
    diff=own-ref
    return dict(candidate=float(own.mean()),random_intercept=float(ref.mean()),
                candidate_minus_random=[float(diff.mean()),*np.quantile(diff[draws].mean(1),[.025,.975]).tolist()])


def main(name):
    x,y,s,groups,classes=fc.load(name)
    tr=np.flatnonzero(s!="test")
    te=np.flatnonzero(s=="test")
    fr=np.array([int(hashlib.sha256(("clone-v1-"+str(g)).encode()).hexdigest()[:12],16)%4 for g in groups])
    folds=[(tr[fr[tr]!=f],tr[fr[tr]==f]) for f in range(4)]
    _,ptr,p,_,_=fc.fitted(x,y.sum(2),tr,te,folds)
    old=np.load(SOURCE/(name+"-pred.npz"))
    assert np.max(abs(p-old["p"]))<1e-9
    inners=[(np.flatnonzero(fr[tr]!=f),np.flatnonzero(fr[tr]==f)) for f in range(4)]
    params=[(b,k,r) for b in (.03,.15,.4) for k in (.65,1.,1.5) for r in (False,True)]
    scores=[]
    for config in params:
        score=0.
        for a,b in inners:
            z,w=offsets(y[tr[a]],ptr[a],config)
            pred=predictions(z,w,ptr[b],2)
            score+=fc.loss(y[tr[b]],pred).sum()
        scores.append(score/len(tr))
    best=params[np.argmin(scores)]
    z,w=offsets(y[tr],ptr,best)
    second=predictions(z,w,p,2)
    tfile=np.load(SOURCE/(name+"-triple.npz"))
    where={g:i for i,g in enumerate(old["group"])}
    mi=[where[g] for g in tfile["group"]]
    third=predictions(z,w,p[mi],3)
    m2_error=float(np.max(abs(second.sum(2)-p)))
    m3_error=float(np.max(abs(third.sum(3)-second[mi])))
    assert max(m2_error,m3_error)<3.e-7
    np.savez_compressed(name+"-review.npz",source=tr,holdout=te,groups=old["group"],test3=tfile["group"],
                        p=p,offsets=z,weights=w,pair=second,triple=third,validation=scores)
    return dict(train=len(tr),test2=len(te),test3=len(mi),config=best,margin_error=m2_error,pair_error=m3_error,
                pairs=compare(y[te],old["balanced fate cloud"],second),
                triples=compare(tfile["y"],tfile["balanced fate cloud"],third))


if __name__=="__main__":
    panel=sys.argv[1]
    result=main(panel)
    Path(panel+"-review.json").write_text(json.dumps(result,indent=2))
    print(panel,result,flush=True)
