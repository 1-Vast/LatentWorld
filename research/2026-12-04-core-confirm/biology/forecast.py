"""Train on early RNA. All joint outcomes receive one vote per held-out clone."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

ROOT = Path("/root/autodl-tmp/lcw_origin_information50_20261203/panels")


def load(name):
    d = np.load(ROOT / (name + ".npz"))
    if "rep" in d:
        a, b = np.asarray(d["rep"], float).transpose(1, 0, 2)
        keep = (a.sum(1) > 0) & (b.sum(1) > 0)
        pair = a[:, :, None] * b[:, None, :]
        pair = pair + pair.transpose(0, 2, 1)
    else:
        a = np.rint(d["y"] * d["future_n"][:, None])
        assert np.allclose(a, d["y"] * d["future_n"][:, None], atol=2e-5)
        keep = a.sum(1) >= 2
        pair = a[:, :, None] * a[:, None, :] - a[:, :, None] * np.eye(a.shape[1])
    pair = np.asarray(pair[keep], float)
    pair /= pair.sum((1, 2))[:, None, None]
    return d["x"][keep], pair, d["split"][keep], d["group"][keep], d["classes"]


def loss(y, pred):
    return -(y * np.log(np.maximum(pred, 1e-14))).reshape(len(y), -1).sum(1)


def reg(a, center, sm):
    a = np.maximum(a, 0)
    s = a.sum(1, keepdims=True)
    u = np.divide(a, s, out=np.broadcast_to(center, a.shape).copy(), where=s > 0)
    return (1-sm)*u + sm*center


def candidates(x, target, tr, va):
    x = (x-x[tr].mean(0))/np.maximum(x[tr].std(0), 1e-4)
    design = x[tr]
    d = cdist(design, design, "sqeuclidean")
    dv = cdist(x[va], design, "sqeuclidean")
    bw = max(np.median(d), 1e-4)
    y = target[tr].reshape(len(tr), -1)
    center = y.mean(0) + .0001/y.shape[1]
    center = center / center.sum()
    preds = {"mean": np.broadcast_to(center, (len(va), len(center))).copy()}
    for b in (.125, .5, 2):
        dist = -dv/(b*bw)
        w = np.exp(dist-dist.max(1, keepdims=True))
        preds[f"neighbor{b}"] = reg((w@ y)/w.sum(1, keepdims=True), center, .03)
    kernels = {"linear": (design@design.T/design.shape[1], x[va]@design.T/design.shape[1])}
    for b in (.25, 1, 4):
        kernels[f"rbf{b}"] = (np.exp(-d/(b*bw)), np.exp(-dv/(b*bw)))
    for typ, (k, kv) in kernels.items():
        kv = kv-k.mean(0)[None,:]-kv.mean(1)[:,None]+k.mean()
        k = k-k.mean(0)[None,:]-k.mean(1)[:,None]+k.mean()
        eig, u = np.linalg.eigh(k)
        left = kv@u
        right = u.T@(y-y.mean(0))
        for lam in (.01,.1,1,10):
            f = (left/(np.maximum(eig, 0)+lam))@right+y.mean(0)
            for sm in (.05,.25,.55):
                preds[f"{typ}-{lam}-{sm}"] = reg(f, center, sm)
    return {k:v.reshape((len(va),)+target.shape[1:]) for k,v in preds.items()}


def fitted(x, y, tr, te, folds):
    scores = {}
    oof = {}
    for train, valid in folds:
        for name, pred in candidates(x,y,train,valid).items():
            scores[name] = scores.get(name,0)+loss(y[valid],pred).sum()
            if name not in oof:
                oof[name] = np.zeros_like(y)
            oof[name][valid] = pred
    best = min(scores, key=scores.get)
    scored = candidates(x,y,tr,te)
    return best, oof[best][tr], scored[best], scored["mean"], scores[best]/len(tr)


def fate_specific(p, s):
    a = p*(1-s)
    return p[:,:,None]*s*np.eye(p.shape[1])+a[:,:,None]*a[:,None,:]/a.sum(1)[:,None,None]


def fit_share(p, y, penalty):
    def obj(s):
        q = fate_specific(p,s)
        r = -y/np.maximum(q,1e-14)
        a = p*(1-s)
        v = a/a.sum(1)[:,None]
        rv = (r*v[:,None,:]).sum(2)
        deriv = p*(np.diagonal(r,axis1=1,axis2=2)-2*rv+(v*rv).sum(1)[:,None])
        return loss(y,q).mean()+penalty*np.var(s), deriv.mean(0)+2*penalty*(s-s.mean())/len(s)
    out = minimize(obj,np.full(p.shape[1],.5),jac=True,method="L-BFGS-B",
                   bounds=[(.001,.999)]*p.shape[1],options={"maxiter":120})
    return out.x


def balance(p, base):
    # Symmetric scaling of a strictly positive base table to known row margins.
    s = np.ones_like(p)
    for _ in range(150):
        s *= np.sqrt(p/np.maximum(s*(s@base),1e-25))
    q = s[:,:,None]*base*s[:,None,:]
    assert np.max(np.abs(q.sum(2)-p)) < 5e-5
    return q


def covariance_model(p, y, beta, mix, empirical):
    m = y.sum(2)
    avg = m.mean(0)+1e-5/p.shape[1]
    avg /= avg.sum()
    ind = np.outer(avg,avg)
    if empirical:
        base = y.mean(0)
    else:
        f = (1-beta)*m+beta*avg
        base = f.T@f/len(f)
    base = (1-mix)*base+mix*ind
    base = base+.00001*ind
    return balance(p,base)


def evaluate(name):
    x,y,split,groups,classes = load(name)
    tr,te = np.where(split!="test")[0],np.where(split=="test")[0]
    fr = np.array([int(hashlib.sha256(("clone-v1-"+str(g)).encode()).hexdigest()[:12],16)%4 for g in groups])
    folds = [(tr[fr[tr]!=f],tr[fr[tr]==f]) for f in range(4)]
    pm, ptr, p, _, _ = fitted(x,y.sum(2),tr,te,folds)
    jm, _, direct, common, _ = fitted(x,y,tr,te,folds)
    pred = {"RNA direct joint":direct,"common":common,"independent":p[:,:,None]*p[:,None,:]}
    rhos = np.linspace(0,.98,50)
    rho = min(rhos,key=lambda a:loss(y[tr],fate_specific(ptr,a)).sum())
    pred["uniform share"] = fate_specific(p,rho)
    config = {"marginal":pm,"direct":jm,"rho":float(rho)}
    # Inner holdouts only choose approximate regularization using out-of-fold marginals.
    # ptr already uses held-out origin predictions. All final tests remain untouched.
    ytr = y[tr]
    inner = [(np.where(fr[tr]!=f)[0],np.where(fr[tr]==f)[0]) for f in range(4)]
    pen = min([.01,.1,1,10],key=lambda l:sum(loss(ytr[b],fate_specific(ptr[b],fit_share(ptr[a],ytr[a],l))).sum() for a,b in inner))
    fitted_s = fit_share(ptr,ytr,pen)
    pred["fate-specific share"] = fate_specific(p,fitted_s)
    config.update(pen=float(pen),s=fitted_s.tolist())
    for label, empirical in [("balanced fate cloud",False),("balanced empirical pairs",True)]:
        settings = [(0.,m) for m in (.005,.03,.1,.3,.6,.9)]
        if not empirical:
            settings += [(b,m) for b in (.1,.25,.5) for m in (.005,.05,.2)]
        def cv(par):
            return sum(loss(ytr[b],covariance_model(ptr[b],ytr[a],*par,empirical)).sum() for a,b in inner)
        beta,mix = min(settings,key=cv)
        pred[label] = covariance_model(p,ytr,beta,mix,empirical)
        config[label] = [beta,mix]
    metrics = {k:float(loss(y[te],v).mean()) for k,v in pred.items()}
    rng = np.random.default_rng(713)
    samples = rng.integers(len(te),size=(10000,len(te)))
    comparisons = {}
    for label in ("fate-specific share","balanced fate cloud","balanced empirical pairs"):
        own = pred[label]
        shuffle = np.mean([loss(y[te],own[np.roll(np.arange(len(te)),i)]) for i in range(1,len(te))],axis=0)
        for k,other in {**{k:loss(y[te],v) for k,v in pred.items()},"swapped origin":shuffle}.items():
            diff = loss(y[te],own)-other
            comparisons[label+" minus "+k] = [float(diff.mean()),*np.quantile(diff[samples].mean(1),[.025,.975]).tolist()]
    np.savez_compressed(name+"-pred.npz",group=groups[te],classes=classes,y=y[te],p=p,**pred)
    return {"train":len(tr),"test":len(te),"classes":classes.tolist(),"config":config,"NLL":metrics,"paired":comparisons}


if __name__ == "__main__":
    out={}
    for panel in ("M-csf","G-csf","CellTag"):
        out[panel] = evaluate(panel)
        print(panel,out[panel]["train"],out[panel]["test"],out[panel]["NLL"],flush=True)
        Path("scores.json").write_text(json.dumps(out,indent=2))
